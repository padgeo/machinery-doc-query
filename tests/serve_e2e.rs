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
use common::{
    azure::{API_KEY, API_VERSION, HASH_SIZE, azure, model_says},
    qdrant_url,
};
use machinery_doc_query::{
    ai::{hash_provider::HashProvider, provider::EmbeddingProvider},
    chunk::Chunk,
    vector_store::qdrant::QdrantStore,
};
use predicates::prelude::*;
use serde_json::json;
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
    start_with(bind, &[], &[])
}

// `start` with more arguments after `--bind`, and more environment variables.
fn start_with(bind: &str, more: &[&str], env: &[(&str, &str)]) -> Server {
    let folder = TempDir::new().unwrap();
    let mut child = serve_command(&folder, qdrant_url(), "hash")
        .args(["serve", "--bind", bind])
        .args(more)
        .envs(env.iter().copied())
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

// The first line of stdout, or a failure after 30 s instead of a test that hangs. The rest is
// read and thrown away until the server stops, so that stdout stays open the way a terminal
// keeps it: closing it early is a different case (a_closed_stdout_does_not_stop_serve).
fn first_line(stdout: ChildStdout) -> String {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut stdout = BufReader::new(stdout);
        let mut line = String::new();
        let _ = stdout.read_line(&mut line);
        let _ = sender.send(line);
        let _ = std::io::copy(&mut stdout, &mut std::io::sink());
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
        &[],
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

// Nobody reads stdout (it was closed, or `serve | head -1`): the startup lines are lost, but the
// server must keep running. println! would panic on the broken pipe and stop it.
#[test]
fn a_closed_stdout_does_not_stop_serve() {
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let docs = TempDir::new().unwrap();
    let folder = TempDir::new().unwrap();
    let child = serve_command(&folder, qdrant_url(), "hash")
        .args(["serve", "--bind", &addr.to_string()])
        .args(["--docs-dir", docs.path().to_str().unwrap()])
        .stdout(writer)
        .stderr(Stdio::null())
        .spawn()
        .expect("the binary starts");
    let mut server = Server { child, addr };

    let started = std::time::Instant::now();
    while TcpStream::connect(addr).is_err() {
        if let Some(status) = server.child.try_wait().unwrap() {
            panic!("serve stopped with {status} when its stdout was closed");
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "serve never listened"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(Duration::from_millis(300));
    assert!(
        server.child.try_wait().unwrap().is_none(),
        "serve stopped after it listened"
    );
    assert!(get(addr, "/health").starts_with("HTTP/1.0 200 OK"));
}

// With RUST_LOG=info every request gets a line on stderr, with its method, path and status,
// and the question in a form is not in it. Without RUST_LOG there is none (the other tests).
#[test]
fn requests_are_logged_with_rust_log_info_and_questions_are_not() {
    let mut server = start_with("127.0.0.1:0", &[], &[("RUST_LOG", "info")]);
    get(server.addr, "/health");
    let mut socket = TcpStream::connect(server.addr).unwrap();
    let form = "question=my+secret+question";
    write!(
        socket,
        "POST /ask HTTP/1.0\r\nHost: {}\r\nHX-Request: true\r\n\
         Content-Type: application/x-www-form-urlencoded\r\nContent-Length: {}\r\n\r\n{form}",
        server.addr,
        form.len()
    )
    .unwrap();
    let mut answer = String::new();
    socket.read_to_string(&mut answer).unwrap();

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
    let health = stderr
        .lines()
        .find(|line| line.contains("uri=/health"))
        .unwrap_or_else(|| panic!("no line for /health: {stderr}"));
    assert!(
        health.contains("INFO") && health.contains("method=GET") && health.contains("status=200"),
        "got: {health}"
    );
    assert!(stderr.contains("method=POST uri=/ask"), "got: {stderr}");
    assert!(
        !stderr.contains("secret"),
        "the question was logged: {stderr}"
    ); // The collection does not exist, so asking failed: one error line, with the reason.
    let errors: Vec<_> = stderr
        .lines()
        .filter(|line| line.contains("ERROR"))
        .collect();
    assert_eq!(errors.len(), 1, "got: {stderr}");
    assert!(errors[0].contains("Run ingest first."), "got: {stderr}");
}

// The default level is warn, so a request writes nothing to stderr.
#[test]
fn requests_are_not_logged_by_default() {
    let mut server = start("127.0.0.1:0");
    get(server.addr, "/health");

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
    assert!(!stderr.contains("uri=/health"), "got: {stderr}");
}

// --web-timeout-secs reaches the server: with a model that takes 5 s and a limit of 1 s, the
// page says it took too long after about a second.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_time_limit_flag_stops_a_slow_answer() {
    let store = QdrantStore::connect(qdrant_url(), None).unwrap();
    let text = "Open the drain valve slowly.";
    let vectors = HashProvider {
        dimensions: HASH_SIZE,
    }
    .embed(&[text])
    .await
    .unwrap();
    let chunk = Chunk {
        source_file: "manual.pdf".into(),
        page_number: 1,
        chunk_index: 0,
        text: text.to_owned(),
    };
    store
        .ensure_collection("serve_time_limit", u64::from(HASH_SIZE), true)
        .await
        .unwrap();
    store
        .upsert_chunks("serve_time_limit", &[chunk], &vectors)
        .await
        .unwrap();
    let answer = json!({"summary": "Too late.", "unable_to_answer": true, "steps": []});
    let azure = azure(model_says(&answer).set_delay(Duration::from_secs(5)), 1).await;
    let uri = azure.uri();

    let (status_line, elapsed) = tokio::task::spawn_blocking(move || {
        let env = [
            ("EMBEDDING_PROVIDER", "azure"),
            ("QDRANT_COLLECTION", "serve_time_limit"),
            ("AZURE_OPENAI_ENDPOINT", uri.as_str()),
            ("AZURE_OPENAI_API_KEY", API_KEY),
            ("AZURE_OPENAI_API_VERSION", API_VERSION),
            ("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "emb-e2e"),
            ("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-e2e"),
        ];
        let server = start_with("127.0.0.1:0", &["--web-timeout-secs", "1"], &env);
        let started = std::time::Instant::now();
        let mut socket = TcpStream::connect(server.addr).unwrap();
        let form = "question=Open+the+drain+valve+slowly.";
        write!(
            socket,
            "POST /ask HTTP/1.0\r\nHost: {}\r\nHX-Request: true\r\n\
             Content-Type: application/x-www-form-urlencoded\r\nContent-Length: {}\r\n\r\n{form}",
            server.addr,
            form.len()
        )
        .unwrap();
        let mut answer = String::new();
        socket.read_to_string(&mut answer).unwrap();
        (answer, started.elapsed())
    })
    .await
    .unwrap();

    assert!(elapsed < Duration::from_secs(4), "took {elapsed:?}");
    assert!(
        status_line.starts_with("HTTP/1.0 504"),
        "got: {status_line}"
    );
    assert!(
        status_line.contains("stopped after 1 seconds"),
        "got: {status_line}"
    );
}
