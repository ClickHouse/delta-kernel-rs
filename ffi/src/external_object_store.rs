//! An [`ObjectStore`] that reads through callbacks of the engine, so that the kernel reads a table
//! with the I/O stack of the engine instead of its own object store client.
//!
//! The engine passes an [`ExternalObjectStorage`] to [`builder_with_external_object_store`]. Only
//! reading is supported: getting whole objects, ranges, and metadata, and listing. Writes return
//! [`ObjectStoreError::NotSupported`].
//!
//! The callbacks are blocking. The kernel calls them on the blocking thread pool of the tokio
//! runtime of the engine, concurrently from several threads.
//!
//! The key of an object is its [`Path`] as it is, as for the object store clients of
//! `object_store`: the kernel passes `Path::as_ref` to the callbacks, and a listed key becomes a
//! path with [`Path::parse`]. Thus the order of the keys is the order of the paths.
//!
//! [`builder_with_external_object_store`]: crate::builder_with_external_object_store

use std::fmt;
use std::os::raw::c_void;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use delta_kernel::object_store::path::Path;
use delta_kernel::object_store::{
    self, Attributes, CopyOptions, Error as ObjectStoreError, GetOptions, GetRange, GetResult,
    GetResultPayload, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult, Result as ObjectStoreResult,
};
use delta_kernel::KernelError;
use futures::stream::BoxStream;
use futures::{StreamExt as _, TryStreamExt as _};

use crate::error::{EngineExecError, EngineExecResult, FFIKernelError};
use crate::{
    kernel_string_slice, FfiSlice, KernelBytesSlice, KernelStringSlice, TryFromStringSlice,
};

const STORE: &str = "ExternalObjectStore";

/// The metadata of an object.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExternalObjectMeta {
    /// The size of the object in bytes.
    pub size: u64,
    /// The time of the last modification of the object, in milliseconds since the Unix epoch.
    pub last_modified_ms: i64,
}

/// A listed object.
#[repr(C)]
pub struct ExternalObject {
    /// The key of the object.
    pub path: KernelStringSlice,
    /// The metadata of the object.
    pub meta: ExternalObjectMeta,
}

/// Listed objects: `len` objects from `ptr`, which can be any pointer when `len` is zero.
///
/// The types in the signatures of the callbacks are not generic: rustc encodes a generic `repr(C)`
/// type in the CFI type id of a function without its arguments, while the C++ header declares a
/// template, so a call through a callback with a generic type fails the CFI check.
#[repr(C)]
pub struct ExternalObjects {
    /// The first object.
    pub ptr: *const ExternalObject,
    /// The number of objects.
    pub len: usize,
}

/// The result of an [`ExternalReadFn`]: the metadata of the whole object, or the failure.
///
/// cbindgen:prefix-with-name=true
#[repr(C)]
pub enum ExternalReadResult {
    Success(ExternalObjectMeta),
    Failure(EngineExecError),
    Uninit,
}

/// The result of an [`ExternalListFn`]: `true` on success, or the failure.
///
/// cbindgen:prefix-with-name=true
#[repr(C)]
pub enum ExternalListResult {
    Success(bool),
    Failure(EngineExecError),
    Uninit,
}

/// Appends `data` to `sink`. The bytes are borrowed for the call, which copies them.
pub type ExternalPushBytesFn = extern "C" fn(sink: *mut c_void, data: KernelBytesSlice);

/// Appends `objects` to `sink`. The objects and their paths are borrowed for the call, which
/// copies them.
///
/// Returns false when the kernel needs no more objects: the engine should then stop listing and
/// report success.
pub type ExternalPushObjectsFn = extern "C" fn(sink: *mut c_void, objects: ExternalObjects) -> bool;

/// Reads the bytes `[offset, min(offset + length, size))` of the object at `path` and pushes them
/// to `sink` with `push`, in order, in any number of calls. A `length` of 0 reads only the
/// metadata, and `u64::MAX` reads up to the end of the object. When `from_end` is true, reads the
/// last `min(length, size)` bytes of the object instead, and `offset` is ignored.
///
/// Writes the metadata of the whole object into `out` on success. A missing object is a failure
/// with [`FFIKernelError::FileNotFoundError`].
pub type ExternalReadFn = extern "C" fn(
    context: *mut c_void,
    path: KernelStringSlice,
    offset: u64,
    length: u64,
    from_end: bool,
    sink: *mut c_void,
    push: ExternalPushBytesFn,
    out: *mut ExternalReadResult,
);

/// Lists the objects under the directory `prefix` recursively and pushes them to `sink` with
/// `push`, in any number of calls. When `start_after` is not empty, the objects up to and including
/// it may be omitted.
///
/// The objects are passed to the kernel as they are pushed, so they must come in the lexicographic
/// order of their keys, as the listings of S3, Azure and GCS do, unless the table is at a `file`
/// URL, whose listing the kernel sorts. The kernel stops reading a listing once it has the objects
/// it needs, and then `push` returns false.
///
/// Writes `true` into `out` on success.
pub type ExternalListFn = extern "C" fn(
    context: *mut c_void,
    prefix: KernelStringSlice,
    start_after: KernelStringSlice,
    sink: *mut c_void,
    push: ExternalPushObjectsFn,
    out: *mut ExternalListResult,
);

/// The callbacks through which the kernel reads objects, and the context of the engine they take.
///
/// The callbacks must be safe to call from any thread concurrently. A sink is valid only during the
/// call it is passed to: the engine pushes to it from the calling thread and does not keep it.
#[repr(C)]
#[derive(Debug)]
pub struct ExternalObjectStorage {
    /// The context of the engine, passed to every callback.
    pub context: *mut c_void,
    /// Reads an object or its metadata.
    pub read: ExternalReadFn,
    /// Lists objects.
    pub list: ExternalListFn,
    /// Frees `context`. Called exactly once, from any thread, when the kernel no longer needs the
    /// storage.
    pub free_context: extern "C" fn(context: *mut c_void),
}

/// An [`ObjectStore`] that reads through an [`ExternalObjectStorage`].
pub(crate) struct ExternalObjectStore {
    storage: Arc<OwnedStorage>,
}

impl ExternalObjectStore {
    /// Takes the ownership of the context of `storage`.
    pub(crate) fn new(storage: ExternalObjectStorage) -> Self {
        Self {
            storage: Arc::new(OwnedStorage(storage)),
        }
    }

    fn list_impl(
        &self,
        prefix: Option<&Path>,
        offset: Option<&Path>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        let storage = self.storage.clone();
        let prefix = prefix.cloned();
        let offset = offset.cloned();
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            let mut objects = Vec::new();
            let result = storage.list(prefix, offset, &mut |batch| {
                objects.extend(batch);
                true
            });
            let objects = result.map(|()| futures::stream::iter(objects.into_iter().map(Ok)));
            return futures::stream::once(futures::future::ready(objects))
                .try_flatten()
                .boxed();
        };

        // The listing runs on a blocking thread and hands its batches over one by one, so that
        // dropping the stream stops the listing of the engine at its next push.
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        runtime.spawn_blocking(move || {
            let result = storage.list(prefix, offset, &mut |batch| {
                sender.blocking_send(Ok(batch)).is_ok()
            });
            if let Err(error) = result {
                let _ = sender.blocking_send(Err(error));
            }
        });
        futures::stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|batch| (batch, receiver))
        })
        .map_ok(|objects: Vec<ObjectMeta>| futures::stream::iter(objects.into_iter().map(Ok)))
        .try_flatten()
        .boxed()
    }
}

impl fmt::Debug for ExternalObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{STORE}")
    }
}

impl fmt::Display for ExternalObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{STORE}")
    }
}

#[async_trait]
impl ObjectStore for ExternalObjectStore {
    async fn get_opts(&self, location: &Path, options: GetOptions) -> ObjectStoreResult<GetResult> {
        let storage = self.storage.clone();
        let location = location.clone();
        run_blocking(move || storage.get(location, options)).await
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.list_impl(prefix, None)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.list_impl(prefix, Some(offset))
    }

    async fn put_opts(
        &self,
        _location: &Path,
        _payload: PutPayload,
        _opts: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        Err(not_supported("put"))
    }

    async fn put_multipart_opts(
        &self,
        _location: &Path,
        _opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        Err(not_supported("multipart upload"))
    }

    fn delete_stream(
        &self,
        _locations: BoxStream<'static, ObjectStoreResult<Path>>,
    ) -> BoxStream<'static, ObjectStoreResult<Path>> {
        futures::stream::once(futures::future::ready(Err(not_supported("delete")))).boxed()
    }

    async fn list_with_delimiter(&self, _prefix: Option<&Path>) -> ObjectStoreResult<ListResult> {
        Err(not_supported("list_with_delimiter"))
    }

    async fn copy_opts(
        &self,
        _from: &Path,
        _to: &Path,
        _options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        Err(not_supported("copy"))
    }
}

/// Owns an [`ExternalObjectStorage`] and frees its context on drop.
struct OwnedStorage(ExternalObjectStorage);

// SAFETY: the engine guarantees that the callbacks are safe to call from any thread concurrently,
// and that the context may be freed from any thread.
unsafe impl Send for OwnedStorage {}
// SAFETY: see above.
unsafe impl Sync for OwnedStorage {}

impl Drop for OwnedStorage {
    fn drop(&mut self) {
        (self.0.free_context)(self.0.context);
    }
}

impl OwnedStorage {
    fn read(
        &self,
        key: &str,
        offset: u64,
        length: u64,
        from_end: bool,
    ) -> ObjectStoreResult<(Vec<u8>, ExternalObjectMeta)> {
        let mut sink = BytesSink::default();
        let mut out = ExternalReadResult::Uninit;
        (self.0.read)(
            self.0.context,
            kernel_string_slice!(key),
            offset,
            length,
            from_end,
            &mut sink as *mut BytesSink as *mut c_void,
            push_bytes,
            &mut out,
        );
        let meta = exec_result(out.into(), key, "read")?;
        if let Some(error) = sink.error {
            return Err(generic_error(error));
        }
        Ok((sink.data, meta))
    }

    fn get(&self, location: Path, options: GetOptions) -> ObjectStoreResult<GetResult> {
        let key = location.as_ref().to_string();
        if let Some(range) = &options.range {
            range.is_valid().map_err(generic_error)?;
        }

        let (offset, length, from_end) = match &options.range {
            _ if options.head => (0, 0, false),
            None => (0, u64::MAX, false),
            Some(GetRange::Bounded(range)) => (range.start, range.end - range.start, false),
            Some(GetRange::Offset(offset)) => (*offset, u64::MAX, false),
            Some(GetRange::Suffix(suffix)) => (0, *suffix, true),
        };
        let (data, external_meta) = self.read(&key, offset, length, from_end)?;

        let last_modified = chrono::DateTime::from_timestamp_millis(external_meta.last_modified_ms)
            .ok_or_else(|| {
                generic_error(format!(
                    "invalid modification time {} of `{key}`",
                    external_meta.last_modified_ms
                ))
            })?;
        let meta = ObjectMeta {
            location,
            last_modified,
            size: external_meta.size,
            e_tag: None,
            version: None,
        };
        options.check_preconditions(&meta)?;

        if options.head {
            let size = meta.size;
            return Ok(object_store::delta_kernel_compat::get_result(
                GetResultPayload::Stream(Box::pin(futures::stream::empty())),
                meta,
                0..size,
                Attributes::new(),
            ));
        }

        let range = match &options.range {
            Some(range) => range.as_range(meta.size).map_err(generic_error)?,
            None => 0..meta.size,
        };
        if data.len() as u64 != range.end - range.start {
            return Err(generic_error(format!(
                "read {} bytes of `{key}` instead of the bytes {range:?} of its {} bytes",
                data.len(),
                meta.size
            )));
        }

        let data = Bytes::from(data);
        Ok(object_store::delta_kernel_compat::get_result(
            GetResultPayload::Stream(Box::pin(futures::stream::once(futures::future::ready(Ok(
                data,
            ))))),
            meta,
            range,
            Attributes::new(),
        ))
    }

    /// Lists the objects under `prefix` after `offset`, passing them to `on_batch` in the order of
    /// the engine until it returns false.
    fn list(
        &self,
        prefix: Option<Path>,
        offset: Option<Path>,
        on_batch: &mut dyn FnMut(Vec<ObjectMeta>) -> bool,
    ) -> ObjectStoreResult<()> {
        let prefix_key = prefix.as_ref().map(Path::as_ref).unwrap_or_default();
        let start_after = offset.as_ref().map(Path::as_ref).unwrap_or_default();

        let mut sink = ObjectsSink {
            offset: offset.clone(),
            on_batch,
            error: None,
        };
        let mut out = ExternalListResult::Uninit;
        (self.0.list)(
            self.0.context,
            kernel_string_slice!(prefix_key),
            kernel_string_slice!(start_after),
            &mut sink as *mut ObjectsSink as *mut c_void,
            push_objects,
            &mut out,
        );
        exec_result(out.into(), &prefix_key, "list")?;
        if let Some(error) = sink.error {
            return Err(generic_error(error));
        }
        Ok(())
    }
}

#[derive(Default)]
struct BytesSink {
    data: Vec<u8>,
    error: Option<KernelError>,
}

struct ObjectsSink<'a> {
    offset: Option<Path>,
    on_batch: &'a mut dyn FnMut(Vec<ObjectMeta>) -> bool,
    error: Option<KernelError>,
}

extern "C" fn push_bytes(sink: *mut c_void, data: KernelBytesSlice) {
    // SAFETY: `sink` is the `BytesSink` that `OwnedStorage::read` passes to the callback, which
    // pushes from the calling thread during the call.
    let sink = unsafe { &mut *(sink as *mut BytesSink) };
    if sink.error.is_some() {
        return;
    }
    // SAFETY: the engine passes a valid slice, borrowed for this call.
    match unsafe { data.try_as_slice() } {
        Ok(data) => sink.data.extend_from_slice(data),
        Err(error) => sink.error = Some(error),
    }
}

extern "C" fn push_objects(sink: *mut c_void, objects: ExternalObjects) -> bool {
    // SAFETY: `sink` is the `ObjectsSink` that `OwnedStorage::list` passes to the callback, which
    // pushes from the calling thread during the call.
    let sink = unsafe { &mut *(sink as *mut ObjectsSink<'_>) };
    if sink.error.is_some() {
        return false;
    }
    // SAFETY: the engine passes a valid slice, borrowed for this call.
    let objects = FfiSlice {
        ptr: objects.ptr,
        len: objects.len,
    };
    let result = unsafe { objects.try_as_slice() }.and_then(|objects| {
        objects
            .iter()
            .map(object_meta)
            .collect::<Result<Vec<_>, _>>()
    });
    match result {
        Ok(mut objects) => {
            if let Some(offset) = &sink.offset {
                objects.retain(|object| &object.location > offset);
            }
            objects.is_empty() || (sink.on_batch)(objects)
        }
        Err(error) => {
            sink.error = Some(error);
            false
        }
    }
}

fn object_meta(object: &ExternalObject) -> Result<ObjectMeta, KernelError> {
    // SAFETY: the path of a pushed object is borrowed for the push.
    let path: &str = unsafe { TryFromStringSlice::try_from_slice(&object.path) }?;
    let last_modified = chrono::DateTime::from_timestamp_millis(object.meta.last_modified_ms)
        .ok_or_else(|| {
            KernelError::generic(format!(
                "invalid modification time {} of `{path}`",
                object.meta.last_modified_ms
            ))
        })?;
    let location = Path::parse(path)
        .map_err(|error| KernelError::generic(format!("invalid listed key `{path}`: {error}")))?;
    Ok(ObjectMeta {
        location,
        last_modified,
        size: object.meta.size,
        e_tag: None,
        version: None,
    })
}

impl From<ExternalReadResult> for EngineExecResult<ExternalObjectMeta> {
    fn from(result: ExternalReadResult) -> Self {
        match result {
            ExternalReadResult::Success(meta) => EngineExecResult::Success(meta),
            ExternalReadResult::Failure(error) => EngineExecResult::Failure(error),
            ExternalReadResult::Uninit => EngineExecResult::Uninit,
        }
    }
}

impl From<ExternalListResult> for EngineExecResult<bool> {
    fn from(result: ExternalListResult) -> Self {
        match result {
            ExternalListResult::Success(done) => EngineExecResult::Success(done),
            ExternalListResult::Failure(error) => EngineExecResult::Failure(error),
            ExternalListResult::Uninit => EngineExecResult::Uninit,
        }
    }
}

fn exec_result<T>(out: EngineExecResult<T>, key: &str, operation: &str) -> ObjectStoreResult<T> {
    match out {
        EngineExecResult::Success(value) => Ok(value),
        EngineExecResult::Failure(error) => Err(engine_error(error, key)),
        EngineExecResult::Uninit => Err(generic_error(format!(
            "the engine returned from the {operation} of `{key}` without writing the result"
        ))),
    }
}

fn engine_error(error: EngineExecError, key: &str) -> ObjectStoreError {
    let not_found = error.etype == FFIKernelError::FileNotFoundError;
    let error = KernelError::from(error);
    if not_found {
        ObjectStoreError::NotFound {
            path: key.to_string(),
            source: Box::new(error),
        }
    } else {
        generic_error(error)
    }
}

async fn run_blocking<T, F>(f: F) -> ObjectStoreResult<T>
where
    F: FnOnce() -> ObjectStoreResult<T> + Send + 'static,
    T: Send + 'static,
{
    match tokio::runtime::Handle::try_current() {
        Ok(runtime) => runtime.spawn_blocking(f).await.map_err(generic_error)?,
        Err(_) => f(),
    }
}

fn generic_error(source: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> ObjectStoreError {
    ObjectStoreError::Generic {
        store: STORE,
        source: source.into(),
    }
}

fn not_supported(operation: &str) -> ObjectStoreError {
    ObjectStoreError::NotSupported {
        source: format!("{STORE} does not support {operation}").into(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Mutex};

    use delta_kernel::object_store::ObjectStoreExt as _;
    use delta_kernel::snapshot::Snapshot;
    use delta_kernel_default_engine::DefaultEngineBuilder;
    use url::Url;

    use super::*;
    use crate::ffi_test_utils::{allocate_err, ok_or_panic};
    use crate::handle::Handle;
    use crate::{
        builder_build, builder_with_external_object_store, free_engine, get_engine_builder,
        kernel_bytes_slice,
    };

    struct Directory {
        root: PathBuf,
        freed: Arc<AtomicUsize>,
        reads: AtomicUsize,
        /// Receives the number of pages pushed by each listing when it returns.
        listed_pages: Mutex<Option<mpsc::Sender<usize>>>,
    }

    fn directory(context: *mut c_void) -> &'static Directory {
        unsafe { &*(context as *const Directory) }
    }

    fn failure(etype: FFIKernelError, message: &str) -> ExternalReadResult {
        ExternalReadResult::Failure(EngineExecError {
            etype,
            message: Handle::from(Box::new(message.to_string())),
        })
    }

    extern "C" fn read(
        context: *mut c_void,
        path: KernelStringSlice,
        offset: u64,
        length: u64,
        from_end: bool,
        sink: *mut c_void,
        push: ExternalPushBytesFn,
        out: *mut ExternalReadResult,
    ) {
        let path: &str = unsafe { TryFromStringSlice::try_from_slice(&path) }.unwrap();
        let file = directory(context).root.join(path);
        directory(context).reads.fetch_add(1, Ordering::SeqCst);
        let result = match std::fs::read(&file) {
            Ok(data) => {
                let offset = if from_end {
                    (data.len() as u64).saturating_sub(length)
                } else {
                    offset
                };
                let start = (offset as usize).min(data.len());
                let end = (start as u64).saturating_add(length).min(data.len() as u64) as usize;
                let chunk = &data[start..end];
                for part in chunk.chunks(3) {
                    push(sink, kernel_bytes_slice!(part));
                }
                ExternalReadResult::Success(ExternalObjectMeta {
                    size: data.len() as u64,
                    last_modified_ms: 1_000,
                })
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                failure(FFIKernelError::FileNotFoundError, &error.to_string())
            }
            Err(error) => failure(FFIKernelError::IOErrorError, &error.to_string()),
        };
        unsafe { *out = result };
    }

    fn list_directory(root: &std::path::Path, dir: &std::path::Path, out: &mut Vec<(String, u64)>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                list_directory(root, &path, out);
            } else {
                let key = path
                    .strip_prefix(root)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string();
                out.push((key, std::fs::metadata(&path).unwrap().len()));
            }
        }
    }

    extern "C" fn list(
        context: *mut c_void,
        prefix: KernelStringSlice,
        start_after: KernelStringSlice,
        sink: *mut c_void,
        push: ExternalPushObjectsFn,
        out: *mut ExternalListResult,
    ) {
        let prefix: &str = unsafe { TryFromStringSlice::try_from_slice(&prefix) }.unwrap();
        let start_after: &str =
            unsafe { TryFromStringSlice::try_from_slice(&start_after) }.unwrap();
        let root = &directory(context).root;
        let mut files = Vec::new();
        list_directory(root, &root.join(prefix), &mut files);
        files.retain(|(key, _)| key.as_str() > start_after);
        files.sort();
        let objects: Vec<_> = files
            .iter()
            .map(|(key, size)| ExternalObject {
                path: kernel_string_slice!(key),
                meta: ExternalObjectMeta {
                    size: *size,
                    last_modified_ms: 1_000,
                },
            })
            .collect();
        let mut pages = 0;
        for page in objects.chunks(2) {
            pages += 1;
            let page = ExternalObjects {
                ptr: page.as_ptr(),
                len: page.len(),
            };
            if !push(sink, page) {
                break;
            }
        }
        if let Some(sender) = directory(context).listed_pages.lock().unwrap().as_ref() {
            sender.send(pages).unwrap();
        }
        unsafe { *out = ExternalListResult::Success(true) };
    }

    extern "C" fn free_context(context: *mut c_void) {
        let directory = unsafe { Box::from_raw(context as *mut Directory) };
        directory.freed.fetch_add(1, Ordering::SeqCst);
    }

    fn storage(root: PathBuf, freed: Arc<AtomicUsize>) -> ExternalObjectStorage {
        ExternalObjectStorage {
            context: Box::into_raw(Box::new(Directory {
                root,
                freed,
                reads: AtomicUsize::new(0),
                listed_pages: Mutex::new(None),
            })) as *mut c_void,
            read,
            list,
            free_context,
        }
    }

    fn test_store() -> (tempfile::TempDir, ExternalObjectStore, Arc<AtomicUsize>) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("table/_delta_log")).unwrap();
        for (name, content) in [
            ("table/_delta_log/00000000000000000000.json", "zero"),
            ("table/_delta_log/00000000000000000001.json", "one"),
            ("table/_delta_log/00000000000000000002.json", "two"),
            ("table/a b#c.parquet", "0123456789"),
        ] {
            std::fs::write(dir.path().join(name), content).unwrap();
        }
        let freed = Arc::new(AtomicUsize::new(0));
        let store = ExternalObjectStore::new(storage(dir.path().to_path_buf(), freed.clone()));
        (dir, store, freed)
    }

    #[tokio::test]
    async fn get_reads_whole_objects_ranges_and_metadata() {
        let (_dir, store, _freed) = test_store();
        let path = Path::parse("table/a b#c.parquet").unwrap();

        let whole = store.get(&path).await.unwrap();
        assert_eq!(whole.meta.size, 10);
        assert_eq!(whole.bytes().await.unwrap(), Bytes::from("0123456789"));

        assert_eq!(
            store.get_range(&path, 2..5).await.unwrap(),
            Bytes::from("234")
        );

        let suffix = store
            .get_opts(
                &path,
                GetOptions {
                    range: Some(GetRange::Suffix(3)),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(suffix.range, 7..10);
        assert_eq!(suffix.bytes().await.unwrap(), Bytes::from("789"));

        let reads = &directory(store.storage.0.context).reads;
        let reads_before = reads.load(Ordering::SeqCst);
        let longer_suffix = store
            .get_opts(
                &path,
                GetOptions {
                    range: Some(GetRange::Suffix(20)),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(longer_suffix.range, 0..10);
        assert_eq!(longer_suffix.bytes().await.unwrap(), Bytes::from("0123456789"));
        assert_eq!(reads.load(Ordering::SeqCst), reads_before + 1);

        let meta = store.head(&path).await.unwrap();
        assert_eq!(meta.size, 10);
        assert_eq!(meta.last_modified.timestamp_millis(), 1_000);
    }

    #[tokio::test]
    async fn get_of_missing_object_is_not_found() {
        let (_dir, store, _freed) = test_store();
        let error = store
            .get(&Path::from("table/missing.json"))
            .await
            .unwrap_err();
        assert!(
            matches!(error, ObjectStoreError::NotFound { .. }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn list_with_offset_is_sorted_and_exclusive() {
        let (_dir, store, _freed) = test_store();
        let prefix = Path::from("table/_delta_log");
        let offset = Path::from("table/_delta_log/00000000000000000000.json");
        let listed: Vec<_> = store
            .list_with_offset(Some(&prefix), &offset)
            .map_ok(|meta| meta.location.to_string())
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            listed,
            vec![
                "table/_delta_log/00000000000000000001.json",
                "table/_delta_log/00000000000000000002.json",
            ]
        );
    }

    #[tokio::test]
    async fn dropping_the_listing_stops_the_engine() {
        let (dir, store, _freed) = test_store();
        std::fs::create_dir_all(dir.path().join("many")).unwrap();
        for i in 0..20 {
            std::fs::write(dir.path().join(format!("many/{i:02}")), "x").unwrap();
        }
        let (sender, receiver) = mpsc::channel();
        *directory(store.storage.0.context)
            .listed_pages
            .lock()
            .unwrap() = Some(sender);

        let prefix = Path::from("many");
        let mut stream = store.list(Some(&prefix));
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.location.as_ref(), "many/00");
        drop(stream);

        let pages = tokio::task::spawn_blocking(move || receiver.recv().unwrap())
            .await
            .unwrap();
        assert!(pages < 10, "the engine pushed {pages} of 10 pages");
    }

    #[tokio::test]
    async fn keys_are_paths_as_they_are() {
        // The URL of the object `table/dv%41.bin` has `%2541`, which the kernel decodes once.
        let (dir, store, _freed) = test_store();
        std::fs::create_dir_all(dir.path().join("keys")).unwrap();
        for name in ["keys/a!b", "keys/a#b", "keys/a$b", "keys/a%41b"] {
            std::fs::write(dir.path().join(name), name).unwrap();
        }

        let path = Path::from_url_path("/keys/a%2541b").unwrap();
        assert_eq!(
            store.get(&path).await.unwrap().bytes().await.unwrap(),
            Bytes::from("keys/a%41b")
        );

        let list = |offset: Option<Path>| {
            let store = &store;
            async move {
                let prefix = Path::parse("keys").unwrap();
                let stream = match &offset {
                    Some(offset) => store.list_with_offset(Some(&prefix), offset),
                    None => store.list(Some(&prefix)),
                };
                stream
                    .map_ok(|meta| meta.location.as_ref().to_string())
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap()
            }
        };
        assert_eq!(
            list(None).await,
            vec!["keys/a!b", "keys/a#b", "keys/a$b", "keys/a%41b"]
        );
        assert_eq!(
            list(Some(Path::parse("keys/a#b").unwrap())).await,
            vec!["keys/a$b", "keys/a%41b"]
        );
    }

    #[tokio::test]
    async fn put_is_not_supported() {
        let (_dir, store, _freed) = test_store();
        let error = store
            .put(&Path::from("table/new.json"), Bytes::from("x").into())
            .await
            .unwrap_err();
        assert!(
            matches!(error, ObjectStoreError::NotSupported { .. }),
            "{error}"
        );
    }

    #[test]
    fn drop_frees_context_once() {
        let (_dir, store, freed) = test_store();
        assert_eq!(freed.load(Ordering::SeqCst), 0);
        drop(store);
        assert_eq!(freed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn snapshot_stops_listing_after_the_commits() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("table/_delta_log");
        std::fs::create_dir_all(log.join("_sidecars")).unwrap();
        for version in 0..2 {
            let name = format!("{version:020}.json");
            std::fs::copy(
                PathBuf::from("../kernel/tests/data/table-with-dv-small/_delta_log").join(&name),
                log.join(&name),
            )
            .unwrap();
        }
        for i in 0..40 {
            std::fs::write(log.join(format!("_sidecars/{i:02}.parquet")), "x").unwrap();
        }

        let (sender, receiver) = mpsc::channel();
        let storage = storage(dir.path().to_path_buf(), Arc::new(AtomicUsize::new(0)));
        // SAFETY: the context is the `Directory` that `storage` has just created.
        let context = unsafe { &*(storage.context as *const Directory) };
        *context.listed_pages.lock().unwrap() = Some(sender);
        let store: Arc<dyn ObjectStore> = Arc::new(ExternalObjectStore::new(storage));
        let engine = DefaultEngineBuilder::new(store).build();
        let snapshot = Snapshot::builder_for("s3://bucket/table/")
            .build(&engine)
            .unwrap();
        assert_eq!(snapshot.version(), 1);

        let pages = receiver.recv().unwrap();
        assert!(pages < 21, "the engine pushed {pages} of 21 pages");
    }

    #[test]
    fn engine_reads_table_through_external_storage() {
        let freed = Arc::new(AtomicUsize::new(0));
        let table =
            std::fs::canonicalize(PathBuf::from("../kernel/tests/data/table-with-dv-small"))
                .unwrap();
        {
            let store: Arc<dyn ObjectStore> = Arc::new(ExternalObjectStore::new(storage(
                PathBuf::from("/"),
                freed.clone(),
            )));
            let engine = DefaultEngineBuilder::new(store).build();
            let url = Url::from_directory_path(&table).unwrap();
            let snapshot = Snapshot::builder_for(url).build(&engine).unwrap();
            assert_eq!(snapshot.version(), 1);
            let files: usize = snapshot
                .scan_builder()
                .build()
                .unwrap()
                .scan_metadata(&engine)
                .unwrap()
                .map(|metadata| {
                    let metadata = metadata.unwrap();
                    metadata
                        .scan_files
                        .selection_vector()
                        .iter()
                        .filter(|s| **s)
                        .count()
                })
                .sum();
            assert_eq!(files, 1);
        }
        assert_eq!(freed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn builder_takes_storage_and_engine_frees_it() {
        let freed = Arc::new(AtomicUsize::new(0));
        let location = "file:///tmp/";
        let storage = storage(PathBuf::from("/"), freed.clone());
        unsafe {
            let builder = ok_or_panic(get_engine_builder(
                kernel_string_slice!(location),
                allocate_err,
            ));
            let builder = ok_or_panic(builder_with_external_object_store(builder, &storage));
            let engine = ok_or_panic(builder_build(builder));
            assert_eq!(freed.load(Ordering::SeqCst), 0);
            free_engine(engine);
        }
        assert_eq!(freed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn builder_rejects_null_storage() {
        let location = "file:///tmp/";
        unsafe {
            let builder = ok_or_panic(get_engine_builder(
                kernel_string_slice!(location),
                allocate_err,
            ));
            let result = builder_with_external_object_store(builder, std::ptr::null());
            assert!(matches!(result, crate::ExternResult::Err(_)));
            if let crate::ExternResult::Err(error) = result {
                crate::ffi_test_utils::recover_error(error);
            }
        }
    }
}
