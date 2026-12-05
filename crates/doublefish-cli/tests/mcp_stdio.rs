use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use serde_json::{json, Value};

/// Exercise the installed client's entry point, including framing, stdout hygiene and EOF.
fn exchange(messages: &[String]) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_doublefish"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for message in messages {
        writeln!(input, "{message}").unwrap();
    }
    drop(input);
    let replies = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
        .collect();
    assert!(child.wait().unwrap().success());
    replies
}

fn request(id: &str, method: &str, params: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string()
}

#[test]
fn handshake_discovery_and_tool_errors_are_recoverable() {
    let init = json!({"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}});
    let replies = exchange(&[
        "invalid JSON".into(),
        request("early", "tools/list", json!({})),
        request("init", "initialize", init),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        request("list", "tools/list", json!({})),
        // A notification must never execute a tool or produce a reply.
        json!({"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "start_export"}}).to_string(),
        request("unknown", "tools/call", json!({"name": "made_up_tool"})),
        request("missing", "tools/call", json!({"name": "start_export"})),
        request("extra", "tools/call", json!({"name": "get_export_status", "arguments": {"job_id": 1, "extra": 0}})),
        request("call", "tools/call", json!({"name": "get_export_status", "arguments": {"job_id": 1}})),
        request("last", "ping", json!({})),
    ]);
    assert_eq!(replies.len(), 9);
    assert_eq!(replies[0]["error"]["code"], -32700);
    assert!(replies[1]["error"].is_object());
    assert_eq!(replies[2]["result"]["protocolVersion"], "2025-11-25");
    let names: Vec<_> =
        replies[3]["result"]["tools"].as_array().unwrap().iter().map(|tool| tool["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["inspect_clip", "preview_frame", "start_export", "get_export_status", "cancel_export"]);
    assert_eq!(replies[4]["error"]["code"], -32602);
    for reply in &replies[5..8] {
        assert_eq!(reply["result"]["isError"], true, "{reply}");
    }
    assert_eq!(replies[8], json!({"jsonrpc": "2.0", "id": "last", "result": {}}));
}

#[test]
fn request_scoped_version_supports_discovery_and_direct_calls() {
    let meta =
        json!({"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}});
    let replies = exchange(&[
        request("discover", "server/discover", json!({"_meta": meta})),
        request("call", "tools/call", json!({"_meta": meta, "name": "cancel_export", "arguments": {"job_id": 123}})),
        request("version", "tools/list", json!({"_meta": {"io.modelcontextprotocol/protocolVersion": "2099-01-01"}})),
    ]);
    assert_eq!(replies.len(), 3);
    assert!(replies[0]["result"]["supportedVersions"].as_array().unwrap().contains(&json!("2026-07-28")));
    assert_eq!(replies[0]["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "doublefish");
    assert_eq!(replies[1]["result"]["resultType"], "complete");
    assert_eq!(replies[1]["result"]["isError"], true);
    assert_eq!(replies[2]["error"]["code"], -32022);
}
