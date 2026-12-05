use serde_json::{json, Map, Value};

const MODERN: &str = "2026-07-28";
const HANDSHAKE_VERSIONS: [&str; 2] = ["2025-11-25", "2025-06-18"];
const VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
const CAPABILITIES_KEY: &str = "io.modelcontextprotocol/clientCapabilities";
const SERVER_KEY: &str = "io.modelcontextprotocol/serverInfo";

fn server_info() -> Value {
    json!({"name": "doublefish", "version": env!("CARGO_PKG_VERSION")})
}

fn versions() -> Vec<&'static str> {
    std::iter::once(MODERN).chain(HANDSHAKE_VERSIONS).collect()
}

pub(super) fn error(id: Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

pub(super) struct Request {
    pub id: Value,
    modern: bool,
}

impl Request {
    fn result(self, mut result: Value) -> Value {
        if self.modern {
            result["resultType"] = json!("complete");
            result["_meta"][SERVER_KEY] = server_info();
        }
        json!({"jsonrpc": "2.0", "id": self.id, "result": result})
    }

    pub fn tool_result(self, result: Result<Value, String>) -> Value {
        self.result(result.unwrap_or_else(super::tool_error))
    }

    fn invalid(self, message: &str) -> Action {
        Action::Reply(error(self.id, -32602, message))
    }
}

pub(super) enum Action {
    Ignore,
    Cancel(Value),
    Reply(Value),
    Call { request: Request, name: String, arguments: Map<String, Value> },
}

#[derive(PartialEq)]
enum Handshake {
    New,
    Initializing,
    Ready,
}

pub(super) struct Session {
    tools: Vec<Value>,
    instructions: &'static str,
    handshake: Handshake,
}

impl Session {
    pub fn new(tools: Vec<Value>, instructions: &'static str) -> Self {
        Self { tools, instructions, handshake: Handshake::New }
    }

    pub fn receive(&mut self, line: &[u8]) -> Action {
        let Ok(message) = serde_json::from_slice::<Value>(line) else {
            return Action::Reply(error(Value::Null, -32700, "Invalid JSON"));
        };
        let method = message["method"].as_str();
        let id = message.get("id");
        if message["jsonrpc"] != "2.0"
            || method.is_none()
            || id.is_some_and(|id| !(id.is_string() || id.is_i64() || id.is_u64()))
        {
            return Action::Reply(error(Value::Null, -32600, "Invalid JSON-RPC request"));
        }
        let method = method.unwrap();
        let params = &message["params"];
        let Some(id) = id else {
            return match method {
                "notifications/initialized" if self.handshake == Handshake::Initializing => {
                    self.handshake = Handshake::Ready;
                    Action::Ignore
                }
                "notifications/cancelled" => Action::Cancel(params["requestId"].clone()),
                _ => Action::Ignore,
            };
        };
        let meta = &params["_meta"];
        let modern = meta.get(VERSION_KEY).is_some() || method == "server/discover";
        let request = Request { id: id.clone(), modern };
        if message.get("params").is_some() && !params.is_object() {
            return request.invalid("params must be an object");
        }
        if modern {
            let Some(version) = meta[VERSION_KEY].as_str() else {
                return request.invalid("Include io.modelcontextprotocol/protocolVersion in params._meta");
            };
            if version != MODERN {
                let mut reply = error(request.id, -32022, "Unsupported protocol version");
                reply["error"]["data"] = json!({"requested": version, "supported": versions()});
                return Action::Reply(reply);
            }
            if !meta[CAPABILITIES_KEY].is_object() {
                return request.invalid("Include io.modelcontextprotocol/clientCapabilities in params._meta");
            }
        } else if method == "initialize" {
            return self.initialize(request, params);
        } else if method != "ping" && self.handshake != Handshake::Ready {
            return request.invalid("Initialize the session or supply per-request MCP protocol metadata");
        }
        match method {
            "ping" => Action::Reply(request.result(json!({}))),
            "server/discover" => Action::Reply(request.result(json!({
                "supportedVersions": versions(), "capabilities": {"tools": {}}, "instructions": self.instructions
            }))),
            "tools/list" if params.get("cursor").is_some() => request.invalid("Unknown tools/list cursor"),
            "tools/list" => Action::Reply(request.result(json!({"tools": self.tools}))),
            "tools/call" => self.tool_call(request, params),
            _ => Action::Reply(error(request.id, -32601, "Method not found")),
        }
    }

    fn initialize(&mut self, request: Request, params: &Value) -> Action {
        if self.handshake != Handshake::New {
            return request.invalid("This session has already initialized");
        }
        let Some(version) = params["protocolVersion"].as_str() else {
            return request.invalid("initialize requires a protocolVersion");
        };
        if !params["capabilities"].is_object()
            || !params["clientInfo"]["name"].is_string()
            || !params["clientInfo"]["version"].is_string()
        {
            return request.invalid("initialize requires capabilities and clientInfo with a name and version");
        }
        let version = if HANDSHAKE_VERSIONS.contains(&version) { version } else { HANDSHAKE_VERSIONS[0] };
        self.handshake = Handshake::Initializing;
        Action::Reply(request.result(json!({
            "protocolVersion": version, "serverInfo": server_info(), "capabilities": {"tools": {}},
            "instructions": self.instructions
        })))
    }

    fn tool_call(&self, request: Request, params: &Value) -> Action {
        let Some(name) = params["name"].as_str() else {
            return request.invalid("tools/call requires a tool name");
        };
        let Some(tool) = self.tools.iter().find(|tool| tool["name"] == name) else {
            return request.invalid(&format!("Unknown tool '{name}'"));
        };
        let arguments = match params.get("arguments") {
            None => Map::new(),
            Some(Value::Object(object)) => object.clone(),
            Some(_) => return request.invalid("arguments must be an object"),
        };
        let schema = &tool["inputSchema"];
        for key in arguments.keys() {
            if schema["properties"].get(key).is_none() {
                return Action::Reply(request.tool_result(Err(format!("Unknown argument '{key}' for {name}"))));
            }
        }
        if let Some(required) = schema["required"].as_array() {
            for key in required.iter().filter_map(Value::as_str) {
                if !arguments.contains_key(key) {
                    return Action::Reply(request.tool_result(Err(format!("{name} requires '{key}'"))));
                }
            }
        }
        Action::Call { request, name: name.into(), arguments }
    }
}
