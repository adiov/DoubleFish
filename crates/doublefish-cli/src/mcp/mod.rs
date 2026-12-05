//! Local MCP service shared by the console converter and the desktop editor.
mod export;
mod media;
mod protocol;

use std::collections::HashMap;
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::sync::Mutex;
use std::thread;

use doublefish_core::CancellationTokenSource;
use serde_json::{json, Map, Value};

/// Desktop implementations deliver calls to the editor's event loop.
pub trait DesktopTools {
    fn tools(&self) -> Vec<Value>;
    fn call(&mut self, name: &str, arguments: &Map<String, Value>) -> Result<Value, String>;
}

enum Backend<'a> {
    Files(export::Exports),
    Desktop(&'a mut dyn DesktopTools),
}

impl Backend<'_> {
    fn tools(&self) -> Vec<Value> {
        match self {
            Self::Files(_) => {
                let mut definitions = media::tools();
                definitions.extend(export::Exports::tools());
                definitions
            }
            Self::Desktop(editor) => editor.tools(),
        }
    }

    fn instructions(&self) -> &'static str {
        match self {
            Self::Files(_) => "Work with local media using absolute paths. Inspect a clip and preview a frame before starting an export. Poll the returned job ID until the export finishes. Keep the connection open while it runs.",
            Self::Desktop(_) => "Open a local file or browse a folder in this connection's DoubleFish window. Wait for desktop_state.editor_ready, then read the clip's available calibration, correction, colour and export choices. Set supported values, seek or trim, and request a preview when preview_ready is true. Queue an export and track it in export_jobs. A person answers any pending confirmation in the window. Keep this connection open while work is running.",
        }
    }
}

pub fn serve_stdio(desktop: Option<&mut dyn DesktopTools>) -> io::Result<()> {
    let backend = match desktop {
        Some(editor) => Backend::Desktop(editor),
        None => Backend::Files(export::Exports::new()),
    };
    serve(io::stdin().lock(), BufWriter::new(io::stdout()), backend)
}

// All inputs are small settings objects. Bound a malformed line before parsing it.
const MAX_LINE_BYTES: usize = 1024 * 1024;

fn serve(mut input: impl BufRead, output: impl Write + Send, mut backend: Backend<'_>) -> io::Result<()> {
    let mut session = protocol::Session::new(backend.tools(), backend.instructions());
    let output = Mutex::new(output);
    let active = Mutex::new(HashMap::<String, CancellationTokenSource>::new());
    let mut line = Vec::new();

    thread::scope(|scope| {
        let result = (|| -> io::Result<()> {
            loop {
                line.clear();
                let bytes = input.by_ref().take(MAX_LINE_BYTES as u64 + 1).read_until(b'\n', &mut line)?;
                if bytes == 0 {
                    return Ok(());
                }
                if bytes > MAX_LINE_BYTES {
                    if line.last() != Some(&b'\n') {
                        input.skip_until(b'\n')?;
                    }
                    send(&output, protocol::error(Value::Null, -32600, "MCP message exceeds 1 MiB"))?;
                    continue;
                }
                match session.receive(&line) {
                    protocol::Action::Ignore => {}
                    protocol::Action::Reply(reply) => send(&output, reply)?,
                    protocol::Action::Cancel(id) => {
                        if let Some(source) = active.lock().unwrap().get(&id.to_string()) {
                            source.cancel();
                        }
                    }
                    protocol::Action::Call { request, name, arguments } => match &mut backend {
                        Backend::Files(_) if matches!(name.as_str(), "inspect_clip" | "preview_frame") => {
                            start_media(scope, &active, &output, request, name, arguments)?;
                        }
                        Backend::Files(exports) => send(&output, request.tool_result(exports.call(&name, &arguments)))?,
                        Backend::Desktop(editor) => send(&output, request.tool_result(editor.call(&name, &arguments)))?,
                    },
                }
            }
        })();
        for source in active.lock().unwrap().values() {
            source.cancel();
        }
        result
    })
}

// Keep stdin available for pings and cancellation while the engine probes or renders a frame.
fn start_media<'a>(
    scope: &'a thread::Scope<'a, '_>,
    active: &'a Mutex<HashMap<String, CancellationTokenSource>>,
    output: &'a Mutex<impl Write + Send>,
    request: protocol::Request,
    name: String,
    arguments: Map<String, Value>,
) -> io::Result<()> {
    let key = request.id.to_string();
    let mut running = active.lock().unwrap();
    if running.contains_key(&key) {
        return send(output, protocol::error(request.id, -32600, "Request ID is already in use"));
    }
    if running.len() >= 2 {
        return send(output, request.tool_result(Err("Two media requests are running. Retry after one finishes.".into())));
    }
    let source = CancellationTokenSource::new();
    let token = source.token();
    running.insert(key.clone(), source);
    drop(running);
    thread::Builder::new().name("doublefish-mcp-media".into()).stack_size(8 * 1024 * 1024).spawn_scoped(
        scope,
        move || {
            let result = media::call(&name, &arguments, &token);
            let mut running = active.lock().unwrap();
            running.remove(&key);
            if !token.is_cancellation_requested() {
                let _ = send(output, request.tool_result(result));
            }
        },
    )?;
    Ok(())
}

fn send(output: &Mutex<impl Write>, message: Value) -> io::Result<()> {
    let mut writer = output.lock().unwrap();
    serde_json::to_writer(&mut *writer, &message)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

fn tool_error(message: String) -> Value {
    json!({"isError": true, "content": [{"type": "text", "text": message}]})
}
