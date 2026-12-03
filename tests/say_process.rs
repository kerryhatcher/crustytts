use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn bare_say_exits_with_missing_text_without_reading_stdin() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_crustytts"))
        .arg("--say")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("--say did not exit with stdin open");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("no text to speak"));
}
