//! Ports of the xUnit tests in modules/DoubleFish.Stabilizer/tests/DoubleFish.Stabilizer.Tests, one file per
//! C# test class, plus checks of the .NET pieces the port had to reproduce.

// The ported tests keep the shape of the C# ones (literal factors, tuple rows, helper signatures).
#![allow(
    clippy::neg_multiply,
    clippy::type_complexity,
    clippy::too_many_arguments
)]

mod dotnet_random;
mod dotnet_tests;
#[allow(dead_code)]
mod support;

mod analyzer_tests;
mod application_and_file_tests;
mod fix_tests;
mod model_tests;
mod noise_tests;
mod regression_tests;
mod smoothing_tests;
