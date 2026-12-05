//! Port of src/DoubleFish.Cli/CommandLine/ParsedArguments.cs.

use std::collections::{HashMap, HashSet};

use crate::{CliError, Result};

/// The test of an optional-value option: says whether a piece of text can be its value.
pub type CanBeItsValue = fn(&str) -> bool;

/// The arguments of one command, split into positional values (file names) and named options.
/// Hand-rolled on purpose: the CLI has no package dependencies.
///
/// Rules:
///
/// - An option starts with two dashes. A *value option* takes the next argument as its value,
///   whatever it looks like, so `--horizon -5,0,2` works. `--name=value` is accepted too.
/// - A *flag* takes no value.
/// - An *optional-value option* may stand alone like a flag or carry a value (see
///   [`ParsedArguments::parse`]); [`ParsedArguments::get_value`] returns an empty text when it
///   stood alone.
/// - Everything else is a positional value. A lone `--` ends the options, for file names that
///   start with dashes.
/// - Unknown options and repeated options are errors, so a typo never silently does nothing.
#[derive(Clone, Debug, Default)]
pub struct ParsedArguments {
    positionals: Vec<String>,
    values: HashMap<String, String>,
    flags: HashSet<String>,
}

impl ParsedArguments {
    /// The values that are not options, in the order given.
    pub fn positionals(&self) -> &[String] {
        &self.positionals
    }

    /// Splits a command's arguments.
    ///
    /// - `arguments`: the arguments after the command name.
    /// - `value_option_names`: names (with the leading dashes) of the options that take a value.
    /// - `flag_names`: names (with the leading dashes) of the options that take no value.
    /// - `optional_value_options`: options whose value may be left out, each with a test that says
    ///   whether a piece of text can be its value. `--name` alone gives an empty value;
    ///   `--name=value` and `--name value` give the value, the second form only when the next
    ///   argument passes the test (so a file name that follows is not swallowed). Empty when the
    ///   command has none.
    ///
    /// # Errors
    /// [`CliError::Usage`] when an option is unknown, repeated, or lacks its value.
    pub fn parse<Argument: AsRef<str>>(
        arguments: &[Argument],
        value_option_names: &[&str],
        flag_names: &[&str],
        optional_value_options: &[(&str, CanBeItsValue)],
    ) -> Result<ParsedArguments> {
        let mut parsed = ParsedArguments::default();
        let mut options_ended = false;

        let mut index = 0;
        while index < arguments.len() {
            let argument = arguments[index].as_ref();
            let is_option = !options_ended && argument.starts_with("--");
            if !is_option {
                parsed.positionals.push(argument.to_string());
                index += 1;
                continue;
            }

            if argument == "--" {
                options_ended = true;
                index += 1;
                continue;
            }

            let (name, mut attached_value) = match argument.find('=') {
                Some(equals_index) => (&argument[..equals_index], Some(argument[equals_index + 1..].to_string())),
                None => (argument, None),
            };

            if flag_names.contains(&name) {
                if attached_value.is_some() {
                    return Err(CliError::usage(format!("Option {name} does not take a value.")));
                }

                parsed.flags.insert(name.to_string());
            } else if let Some((_, can_be_its_value)) = optional_value_options.iter().find(|(option, _)| *option == name) {
                match &attached_value {
                    None => {
                        if index + 1 < arguments.len() && can_be_its_value(arguments[index + 1].as_ref()) {
                            index += 1;
                            attached_value = Some(arguments[index].as_ref().to_string());
                        }
                    }
                    Some(value) => {
                        if !can_be_its_value(value) {
                            return Err(CliError::usage(format!("Option {name}: '{value}' is not a value it accepts.")));
                        }
                    }
                }

                parsed.add_value(name, attached_value.unwrap_or_default())?;
            } else if value_option_names.contains(&name) {
                let value = match attached_value {
                    Some(value) => value,
                    None => {
                        index += 1;
                        if index >= arguments.len() {
                            return Err(CliError::usage(format!("Option {name} needs a value.")));
                        }

                        arguments[index].as_ref().to_string()
                    }
                };

                parsed.add_value(name, value)?;
            } else {
                return Err(CliError::usage(format!("Unknown option '{name}'.")));
            }

            index += 1;
        }

        Ok(parsed)
    }

    /// `values.TryAdd(name, value)`, with the error of a repeated option.
    fn add_value(&mut self, name: &str, value: String) -> Result<()> {
        if self.values.contains_key(name) {
            return Err(CliError::usage(format!("Option {name} was given more than once.")));
        }

        self.values.insert(name.to_string(), value);
        Ok(())
    }

    /// True when the flag was given.
    pub fn has_flag(&self, name: &str) -> bool {
        self.flags.contains(name)
    }

    /// The value of an option, or `None` when it was not given.
    pub fn get_value(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    /// Checks the number of positional values and returns them.
    ///
    /// `descriptions` says what each positional value is, for the error message (for example
    /// "input clip").
    ///
    /// # Errors
    /// [`CliError::Usage`] when too few or too many values were given.
    pub fn require_positionals(&self, descriptions: &[&str]) -> Result<&[String]> {
        if self.positionals.len() < descriptions.len() {
            return Err(CliError::usage(format!("Missing argument: {}.", descriptions[self.positionals.len()])));
        }

        if self.positionals.len() > descriptions.len() {
            return Err(CliError::usage(format!("Unexpected argument '{}'.", self.positionals[descriptions.len()])));
        }

        Ok(&self.positionals)
    }
}
