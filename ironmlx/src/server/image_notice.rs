//! Tells API callers which input images were scaled down to the server's
//! pixel limit, in the `x-ironmlx-image-notice` response header.

use axum::extract::Request;
use axum::http::HeaderValue;
use axum::middleware::Next;
use axum::response::Response;
use std::sync::{Arc, Mutex};

pub(crate) const HEADER: &str = "x-ironmlx-image-notice";

tokio::task_local! {
    static NOTICE: Arc<Mutex<Option<String>>>;
}

/// Runs a request with room for an image notice and adds the header when the
/// handler recorded one. Images are prepared before a handler returns its
/// response head, so streamed responses carry the header too.
pub(crate) async fn attach(request: Request, next: Next) -> Response {
    let cell = Arc::new(Mutex::new(None));
    let mut response = NOTICE.scope(Arc::clone(&cell), next.run(request)).await;
    let notice = cell.lock().ok().and_then(|mut notice| notice.take());
    if let Some(value) = notice.and_then(|notice| HeaderValue::from_str(&notice).ok()) {
        response.headers_mut().insert(HEADER, value);
    }
    response
}

/// Records the images of this request, as `(1-based position, width,
/// height)`, that exceed `limit` pixels and are scaled down to it.
pub(crate) fn record(limit: u64, images: &[(usize, u32, u32)]) {
    if images.is_empty() {
        return;
    }
    let list = images
        .iter()
        .map(|(index, width, height)| format!("image {index} ({width}x{height})"))
        .collect::<Vec<_>>()
        .join(", ");
    let notice = format!("downscaled to the {limit}-pixel limit: {list}");
    tracing::info!(limit, images = images.len(), "input {notice}");
    let _ = NOTICE.try_with(|cell| {
        if let Ok(mut slot) = cell.lock() {
            *slot = Some(notice);
        }
    });
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::routing::get;
    use axum::Router;
    use tower::ServiceExt;

    #[tokio::test]
    async fn recorded_notice_becomes_a_response_header() {
        let app = Router::new()
            .route(
                "/images",
                get(|| async {
                    super::record(4_194_304, &[(1, 4032, 3024), (3, 5000, 4000)]);
                    "ok"
                }),
            )
            .route("/text", get(|| async { "ok" }))
            .layer(axum::middleware::from_fn(super::attach));
        let header = |path: &'static str| {
            let app = app.clone();
            async move {
                app.oneshot(axum::http::Request::get(path).body(Body::empty()).unwrap())
                    .await
                    .unwrap()
                    .headers()
                    .get(super::HEADER)
                    .map(|value| value.to_str().unwrap().to_owned())
            }
        };
        assert_eq!(
            header("/images").await.as_deref(),
            Some("downscaled to the 4194304-pixel limit: image 1 (4032x3024), image 3 (5000x4000)")
        );
        assert_eq!(header("/text").await, None);
    }
}
