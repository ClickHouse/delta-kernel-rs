use std::default::Default;
use std::os::raw::{c_char, c_void};
use std::ptr::NonNull;


#[repr(C)]
pub enum StorageStatus
{
    Ok,
    Error,
}

#[repr(C)]
pub struct ExternalStorage {
    pub ctx: *mut c_void,
    pub read: extern "C" fn(ctx, path: KernelStringSlice, ..., sink: ...) -> StorageStatus,
    pub free_context: extern "C" fn(ctx),
}

fn status_to_result(status: StorageStatus, path: &str, error: Vec<u8>) -> Result<()> {
    match status {
        StorageStatus::Ok => Ok(()),
        StorageStatus::Error => {
            let error_message = String::from_utf8_lossy(&error).to_string();
            Err(crate::Error::ExternalStorageError {
                path: path.to_string(),
                source: error_message,
            })
        }
    }
}

impl ExternalStorage {
    fn read(&self, path: &str, offset: u64, length: u64) -> Result<(Vec<u8>, u64)> {
        let mut data: Vec<u8> = Vec::new();
        let mut error: Vec<u8> = Vec::new();
        let mut file_size: u64 = 0;
        let status = (self.0.read)(
            self.0.ctx,
            kernel_string_slice!(path),
            offset,
            length,
            &mut file_size,
            &mut data as *mut Vec<u8> as *mut c_void,
            &mut error as *mut Vec<u8> as *mut c_void,
            push_bytes,
        );
        status_to_result(status, path, error)?;
        Ok((data, file_size))
    }
}

#[async_trait]
impl ObjectStore for ExternalStorage {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Result<PutResult> {
        Err(crate::Error::NotImplemented {
            operation: "`put_opts`".into(),
            implementer: self.to_string(),
        })
    }  

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        Err(crate::Error::NotImplemented {
            operation: "`put_multipart_opts`".into(),
            implementer: self.to_string(),
        })
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        let 
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        Err(crate::Error::NotImplemented {
            operation: "`put_multipart_opts`".into(),
            implementer: self.to_string(),
        })
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        Err(crate::Error::NotImplemented {
            operation: "`put_multipart_opts`".into(),
            implementer: self.to_string(),
        })
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        Err(crate::Error::NotImplemented {
            operation: "`put_multipart_opts`".into(),
            implementer: self.to_string(),
        })
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        Err(crate::Error::NotImplemented {
            operation: "`put_multipart_opts`".into(),
            implementer: self.to_string(),
        })
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        Err(crate::Error::NotImplemented {
            operation: "`put_multipart_opts`".into(),
            implementer: self.to_string(),
        })
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        Err(crate::Error::NotImplemented {
            operation: "`put_multipart_opts`".into(),
            implementer: self.to_string(),
        })
    }
}
