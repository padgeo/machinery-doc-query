// Runs `machinery-doc-query serve` the way a user does and talks to it over HTTP. The tests
// where it must refuse to start need no Docker. The others need a Qdrant that answers, because
// `serve` checks that before it listens: they use the shared container of tests/common.

mod common;

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    process::{Child, ChildStdout, Command, Stdio},
    time::Duration,
};

use assert_cmd::Command as AssertCommand;
use common::qdrant_url;
use predicates::prelude::*;
use tempfile::TempDir;

// The binary in an empty folder with an empty environment, so neither a .env file nor the
// variables of whoever runs the tests change what it does.
fn serve_command(folder: &TempDir, qdrant_url: &str, provider: &str) -> Command {
    let mut command = Command::new(assert_cmd::cargo::cargo_bin!("machinery-doc-query"));
    command
        .current_dir(folder.path())
        .env_clear()
        .env("QDRANT_URL", qdrant_url)
        .env("EMBEDDING_PROVIDER", provider)
        .env("EMBEDDING_DIMENSIONS", "8");
    command
}

// A local address where nothing listens.
fn no_qdrant() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    format!("http://127.0.0.1:{port}")
}

// A running server. It is killed when the test ends, also when the test fails.
struct Server {
    child: Child,
    addr: SocketAddr,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// Starts `serve` on a port the system picks and reads the address from the line it prints.
fn start(bind: &str) -> Server {
    start_with(bind, &[])
}

// `start` with more arguments after `--bind`.
fn start_with(bind: &str, more: &[&str]) -> Server {
    let folder = TempDir::new().unwrap();
    let mut child = serve_command(&folder, qdrant_url(), "hash")
        .args(["serve", "--bind", bind])
        .args(more)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the binary starts");
    let line = first_line(child.stdout.take().unwrap());
    let addr = line
        .trim_end()
        .strip_prefix("Listening on http://")
        .unwrap_or_else(|| panic!("unexpected first line: {line:?}"))
        .parse()
        .expect("an address and a port");
    Server { child, addr }
}

// The first line of stdout, or a failure after 30 s instead of a test that hangs.
fn first_line(stdout: ChildStdout) -> String {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let _ = BufReader::new(stdout).read_line(&mut line);
        let _ = sender.send(line);
    });
    receiver
        .recv_timeout(Duration::from_secs(30))
        .expect("serve printed nothing within 30 s")
}

// A plain HTTP/1.0 GET: the server closes the connection after the answer.
fn get(addr: SocketAddr, path: &str) -> String {
    let mut socket = TcpStream::connect(addr).expect("the server listens");
    socket
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    write!(socket, "GET {path} HTTP/1.0\r\nHost: {addr}\r\n\r\n").unwrap();
    let mut answer = String::new();
    socket.read_to_string(&mut answer).unwrap();
    answer
}

// ---- refusing to start (no Docker) ----

// The same message as `query` gives, and nothing listens: stdout stays empty.
#[test]
fn a_missing_setting_stops_serve_before_it_listens() {
    let folder = TempDir::new().unwrap();
    AssertCommand::from_std(serve_command(&folder, &no_qdrant(), "azure"))
        .args(["serve", "--bind", "127.0.0.1:0"])
        .timeout(Duration::from_secs(30))
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::contains("AZURE_OPENAI_ENDPOINT"));
}

#[test]
fn a_stopped_qdrant_stops_serve_before_it_listens() {
    let folder = TempDir::new().unwrap();
    let qdrant = no_qdrant();
    AssertCommand::from_std(serve_command(&folder, &qdrant, "hash"))
        .args(["serve", "--bind", "127.0.0.1:0"])
        .timeout(Duration::from_secs(30))
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::contains(format!(
            "Cannot reach Qdrant at {qdrant}"
        )));
}

// A typo in --docs-dir is reported first: Qdrant is down here as well, and is not mentioned.
#[test]
fn a_missing_docs_folder_stops_serve_before_it_listens() {
    let folder = TempDir::new().unwrap();
    AssertCommand::from_std(serve_command(&folder, &no_qdrant(), "hash"))
        .args(["serve", "--bind", "127.0.0.1:0", "--docs-dir", "manualz"])
        .timeout(Duration::from_secs(30))
        .assert()
        .code(1)
        .stdout("")
        .stderr(
            predicate::str::contains("Cannot open the docs folder manualz")
                .and(predicate::str::contains("Cannot reach Qdrant").not()),
        );
}

// ---- a running server (Docker) ----

#[test]
fn serve_prints_the_port_it_got_and_answers_on_it() {
    let server = start("127.0.0.1:0");
    assert_ne!(
        server.addr.port(),
        0,
        "the real port, not the one asked for"
    );

    let health = get(server.addr, "/health");
    assert!(health.starts_with("HTTP/1.0 200 OK"), "got: {health}");
    assert!(health.ends_with("\r\n\r\nok"), "got: {health}");

    let page = get(server.addr, "/");
    assert!(page.starts_with("HTTP/1.0 200 OK"), "got: {page}");
    assert!(page.contains(r#"name="question""#), "got: {page}");

    let htmx = get(server.addr, "/assets/htmx.min.js");
    assert!(htmx.contains("var htmx="), "got the start: {:.200}", htmx);
}

// Ctrl-C stops the server cleanly: exit code 0, not a crash.
#[cfg(unix)]
#[test]
fn ctrl_c_stops_serve_cleanly() {
    let mut server = start("127.0.0.1:0");
    let sent = Command::new("kill")
        .args(["-INT", &server.child.id().to_string()])
        .status()
        .unwrap();
    assert!(sent.success());

    let mut status = None;
    for _ in 0..100 {
        status = server.child.try_wait().unwrap();
        if status.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let status = status.expect("serve did not stop within 10 s of Ctrl-C");
    assert!(status.success(), "got: {status}");
}

// Every interface lets other machines in, so serve says so on stderr, and still starts.
#[test]
fn listening_on_every_interface_prints_a_warning() {
    let mut server = start("0.0.0.0:0");
    assert!(
        get(
            (std::net::Ipv4Addr::LOCALHOST, server.addr.port()).into(),
            "/health"
        )
        .ends_with("ok")
    );

    let _ = server.child.kill();
    let _ = server.child.wait();
    let mut stderr = String::new();
    server
        .child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert!(
        stderr.contains("Warning: 0.0.0.0:") && stderr.contains("no login"),
        "got: {stderr}"
    );
}

// With --docs-dir the PDFs in it are served, by the name a source link uses, and nothing else.
#[test]
fn the_docs_folder_serves_its_pdfs_and_nothing_else() {
    let docs = TempDir::new().unwrap();
    std::fs::write(docs.path().join("pump manual.pdf"), "%PDF-pump").unwrap();
    std::fs::write(docs.path().join(".env"), "AZURE_OPENAI_API_KEY=secret").unwrap();
    let server = start_with(
        "127.0.0.1:0",
        &["--docs-dir", docs.path().to_str().unwrap()],
    );

    let pdf = get(server.addr, "/docs/pump%20manual.pdf");
    assert!(pdf.starts_with("HTTP/1.0 200 OK"), "got: {pdf}");
    assert!(
        pdf.to_ascii_lowercase()
            .contains("content-type: application/pdf"),
        "got: {pdf}"
    );
    assert!(pdf.ends_with("\r\n\r\n%PDF-pump"), "got: {pdf}");

    let env = get(server.addr, "/docs/.env");
    assert!(env.starts_with("HTTP/1.0 404"), "got: {env}");
    assert!(!env.contains("secret"), "got: {env}");
}
