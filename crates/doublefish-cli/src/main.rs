//! The `doublefish` binary: `Program.Main` of src/DoubleFish.Cli/Program.cs.

fn main() {
    // Not `std::env::args`, which panics on an argument that is not valid Unicode: .NET takes
    // such an argument as text with replacement characters.
    let arguments: Vec<String> =
        std::env::args_os().skip(1).map(|argument| argument.to_string_lossy().into_owned()).collect();
    std::process::exit(doublefish_cli::program::main(&arguments));
}
