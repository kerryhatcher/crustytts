use std::process::Command;

#[test]
fn proof_reports_whether_harper_is_enabled() {
    let output = Command::new(env!("CARGO_BIN_EXE_crustytts"))
        .args(["--proof", "This is a test."])
        .output()
        .expect("run proof command");
    assert!(
        output.status.success(),
        "proof exited with {}\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8(output.stdout).expect("proof output is UTF-8");
    #[cfg(feature = "harper")]
    assert!(stdout.contains("--- grammar: harper"), "{stdout}");
    #[cfg(not(feature = "harper"))]
    assert!(stdout.contains("grammar: unavailable"), "{stdout}");
    assert!(stdout.contains("This is a test."), "{stdout}");
}
