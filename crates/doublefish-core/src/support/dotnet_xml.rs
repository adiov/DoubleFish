//! The small part of `System.Xml.Linq` the C# engine uses: loading a document with DTDs
//! prohibited (`XmlReader` with `DtdProcessing.Prohibit`, then `XDocument.Load`), and on the
//! elements `Element(name)` and `Value`.
//!
//! A non-validating reader for well-formed XML 1.0: declaration, comments, processing
//! instructions, CDATA sections, the five predefined entities and character references,
//! attributes and namespace declarations. Anything else that .NET's reader refuses (a DOCTYPE,
//! mismatched tags, text outside the root element, an unknown entity) is an [`XmlError`], which
//! stands for `XmlException`.

use std::fmt;

/// .NET's `XmlException`: the text is not a well-formed document this reader accepts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmlError {
    /// What is wrong.
    pub message: String,
}

impl fmt::Display for XmlError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for XmlError {}

fn error<T>(message: impl Into<String>) -> Result<T, XmlError> {
    Err(XmlError { message: message.into() })
}

/// `XElement`: an element with its attributes and content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XElement {
    /// The local name (`XName.LocalName`).
    pub local_name: String,
    /// The namespace name (`XName.NamespaceName`); empty for no namespace.
    pub namespace_name: String,
    /// The attributes in document order, as (qualified name, value).
    pub attributes: Vec<(String, String)>,
    /// The content in document order.
    pub nodes: Vec<XNode>,
}

/// A piece of element content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XNode {
    /// A child element.
    Element(XElement),
    /// Character data (text and CDATA sections, with references resolved).
    Text(String),
}

impl XElement {
    /// `XElement.Parse(text)`.
    pub fn parse(text: &str) -> Result<XElement, XmlError> {
        let mut reader = Reader { text, position: 0, scopes: Vec::new() };
        reader.read_document()
    }

    /// `XDocument.Load` of a file's bytes, then `document.Root`: the encoding comes from a byte
    /// order mark (UTF-8, UTF-16 in either order) and is UTF-8 without one.
    pub fn load(bytes: &[u8]) -> Result<XElement, XmlError> {
        let text = if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
            std::str::from_utf8(rest).map(str::to_owned).or_else(|_| error("Invalid character in the given encoding."))?
        } else if bytes.starts_with(&[0xFF, 0xFE]) || bytes.starts_with(&[0xFE, 0xFF]) {
            let little_endian = bytes[0] == 0xFF;
            let body = &bytes[2..];
            if body.len() % 2 != 0 {
                return error("Invalid character in the given encoding.");
            }

            let units: Vec<u16> = body
                .chunks_exact(2)
                .map(|pair| if little_endian { u16::from_le_bytes([pair[0], pair[1]]) } else { u16::from_be_bytes([pair[0], pair[1]]) })
                .collect();
            String::from_utf16(&units).or_else(|_| error("Invalid character in the given encoding."))?
        } else {
            std::str::from_utf8(bytes).map(str::to_owned).or_else(|_| error("Invalid character in the given encoding."))?
        };
        XElement::parse(&text)
    }

    /// `XElement.Element(name)` for a name without a namespace: the first child element of that name.
    pub fn element(&self, name: &str) -> Option<&XElement> {
        self.nodes.iter().find_map(|node| match node {
            XNode::Element(element) if element.local_name == name && element.namespace_name.is_empty() => Some(element),
            _ => None,
        })
    }

    /// `XElement.Elements()`: the child elements in document order.
    pub fn elements(&self) -> impl Iterator<Item = &XElement> {
        self.nodes.iter().filter_map(|node| match node {
            XNode::Element(element) => Some(element),
            XNode::Text(_) => None,
        })
    }

    /// `XElement.Value`: the concatenated text of this element and its descendants.
    pub fn value(&self) -> String {
        let mut text = String::new();
        self.append_value(&mut text);
        text
    }

    fn append_value(&self, text: &mut String) {
        for node in &self.nodes {
            match node {
                XNode::Element(element) => element.append_value(text),
                XNode::Text(part) => text.push_str(part),
            }
        }
    }
}

struct Reader<'text> {
    text: &'text str,
    position: usize,
    /// Namespace declarations of the open elements: (prefix, namespace name) lists, innermost last.
    scopes: Vec<Vec<(String, String)>>,
}

impl Reader<'_> {
    fn rest(&self) -> &str {
        &self.text[self.position..]
    }

    fn starts_with(&self, prefix: &str) -> bool {
        self.rest().starts_with(prefix)
    }

    fn skip_white_space(&mut self) {
        let rest = self.rest();
        self.position += rest.len() - rest.trim_start_matches([' ', '\t', '\r', '\n']).len();
    }

    /// Skips up to and past `terminator`.
    fn skip_past(&mut self, terminator: &str, what: &str) -> Result<(), XmlError> {
        match self.rest().find(terminator) {
            Some(offset) => {
                self.position += offset + terminator.len();
                Ok(())
            }
            None => error(format!("Unexpected end of file while parsing {what}.")),
        }
    }

    /// Comments, processing instructions and white space between the parts of the document.
    fn skip_miscellaneous(&mut self) -> Result<(), XmlError> {
        loop {
            self.skip_white_space();
            if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if self.starts_with("<?") {
                // The XML declaration is allowed only at the very start of the document.
                if self.starts_with("<?xml") && self.rest()[5..].starts_with([' ', '\t', '\r', '\n', '?']) {
                    return error("Unexpected XML declaration. The XML declaration must be the first node in the document.");
                }

                self.skip_past("?>", "a processing instruction")?;
            } else {
                return Ok(());
            }
        }
    }

    fn skip_comment(&mut self) -> Result<(), XmlError> {
        self.position += "<!--".len();
        let Some(offset) = self.rest().find("--") else {
            return error("Unexpected end of file while parsing a comment.");
        };
        self.position += offset;
        if !self.starts_with("-->") {
            return error("An XML comment cannot contain '--'.");
        }

        self.position += "-->".len();
        Ok(())
    }

    fn read_document(&mut self) -> Result<XElement, XmlError> {
        // A byte order mark that survived decoding.
        if self.starts_with('\u{FEFF}'.encode_utf8(&mut [0; 4])) {
            self.position += '\u{FEFF}'.len_utf8();
        }

        if self.starts_with("<?xml") && self.rest()[5..].starts_with([' ', '\t', '\r', '\n']) {
            self.skip_past("?>", "the XML declaration")?;
        }

        self.skip_miscellaneous()?;
        if self.starts_with("<!DOCTYPE") {
            return error("For security reasons DTD is prohibited in this XML document.");
        }

        if !self.starts_with("<") {
            return error("Data at the root level is invalid.");
        }

        let root = self.read_element()?;
        self.skip_miscellaneous()?;
        if self.position != self.text.len() {
            return error("There are multiple root elements, or data after the root element.");
        }

        Ok(root)
    }

    fn read_name(&mut self) -> Result<String, XmlError> {
        let rest = self.rest();
        let end = rest
            .find(|character: char| {
                !(character.is_alphanumeric() || matches!(character, '_' | ':' | '-' | '.' | '\u{B7}'))
            })
            .unwrap_or(rest.len());
        let name = rest[..end].to_owned();
        let valid_start = name.chars().next().is_some_and(|first| first.is_alphabetic() || first == '_' || first == ':');
        if !valid_start {
            return error("A name was expected.");
        }

        self.position += end;
        Ok(name)
    }

    /// Reads an element; the position is at its `<`.
    fn read_element(&mut self) -> Result<XElement, XmlError> {
        self.position += 1;
        let qualified_name = self.read_name()?;
        let mut attributes: Vec<(String, String)> = Vec::new();
        let empty = loop {
            let before = self.position;
            self.skip_white_space();
            if self.starts_with("/>") {
                self.position += 2;
                break true;
            }

            if self.starts_with(">") {
                self.position += 1;
                break false;
            }

            if self.position == before {
                return error(format!("The start tag of '{qualified_name}' is not well formed."));
            }

            let name = self.read_name()?;
            self.skip_white_space();
            if !self.starts_with("=") {
                return error(format!("'{name}' is an attribute without a value."));
            }

            self.position += 1;
            self.skip_white_space();
            let quote = match self.rest().chars().next() {
                Some(quote @ ('"' | '\'')) => quote,
                _ => return error(format!("The value of attribute '{name}' is not quoted.")),
            };
            self.position += 1;
            let Some(length) = self.rest().find(quote) else {
                return error("Unexpected end of file while parsing an attribute value.");
            };
            let raw = &self.rest()[..length];
            if raw.contains('<') {
                return error("'<' is an invalid attribute character.");
            }

            let value = resolve_references(raw)?;
            self.position += length + 1;
            if attributes.iter().any(|(existing, _)| *existing == name) {
                return error(format!("'{name}' is a duplicate attribute name."));
            }

            attributes.push((name, value));
        };

        let declarations: Vec<(String, String)> = attributes
            .iter()
            .filter_map(|(name, value)| {
                if name == "xmlns" {
                    Some((String::new(), value.clone()))
                } else {
                    name.strip_prefix("xmlns:").map(|prefix| (prefix.to_owned(), value.clone()))
                }
            })
            .collect();
        self.scopes.push(declarations);
        let (prefix, local_name) = match qualified_name.split_once(':') {
            Some((prefix, local)) => (prefix, local),
            None => ("", qualified_name.as_str()),
        };
        let namespace_name = match self.resolve_prefix(prefix) {
            Some(namespace) => namespace,
            None if prefix.is_empty() => String::new(),
            None => return error(format!("'{prefix}' is an undeclared prefix.")),
        };
        let mut element =
            XElement { local_name: local_name.to_owned(), namespace_name, attributes, nodes: Vec::new() };
        if !empty {
            self.read_content(&mut element, &qualified_name)?;
        }

        self.scopes.pop();
        Ok(element)
    }

    fn resolve_prefix(&self, prefix: &str) -> Option<String> {
        if prefix == "xml" {
            return Some("http://www.w3.org/XML/1998/namespace".to_owned());
        }

        self.scopes
            .iter()
            .rev()
            .flat_map(|scope| scope.iter())
            .find(|(declared, _)| declared == prefix)
            .map(|(_, namespace)| namespace.clone())
    }

    /// Reads the content of an element up to and past its end tag.
    fn read_content(&mut self, element: &mut XElement, qualified_name: &str) -> Result<(), XmlError> {
        let mut text = String::new();
        loop {
            let rest = self.rest();
            let Some(offset) = rest.find('<') else {
                return error(format!("Unexpected end of file. The element '{qualified_name}' is not closed."));
            };
            if offset > 0 {
                let raw = &rest[..offset];
                if raw.contains("]]>") {
                    return error("']]>' is not allowed in character data.");
                }

                // The reader normalizes line ends to a line feed.
                text.push_str(&resolve_references(&raw.replace("\r\n", "\n").replace('\r', "\n"))?);
                self.position += offset;
            }

            if self.starts_with("<![CDATA[") {
                self.position += "<![CDATA[".len();
                let Some(length) = self.rest().find("]]>") else {
                    return error("Unexpected end of file while parsing a CDATA section.");
                };
                text.push_str(&self.rest()[..length].replace("\r\n", "\n").replace('\r', "\n"));
                self.position += length + "]]>".len();
            } else if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if self.starts_with("<?") {
                self.skip_past("?>", "a processing instruction")?;
            } else if self.starts_with("</") {
                self.position += 2;
                let name = self.read_name()?;
                if name != qualified_name {
                    return error(format!("The '{qualified_name}' start tag does not match the end tag of '{name}'."));
                }

                self.skip_white_space();
                if !self.starts_with(">") {
                    return error(format!("The end tag of '{name}' is not well formed."));
                }

                self.position += 1;
                if !is_white_space(&text) {
                    element.nodes.push(XNode::Text(text));
                }

                return Ok(());
            } else if self.starts_with("<!") {
                return error("Unexpected markup declaration inside an element.");
            } else {
                if !is_white_space(&text) {
                    element.nodes.push(XNode::Text(std::mem::take(&mut text)));
                } else {
                    text.clear();
                }

                let child = self.read_element()?;
                element.nodes.push(XNode::Element(child));
            }
        }
    }
}

/// True for text that is empty or only white space. Such text is dropped, as `XElement.Parse` does
/// without `LoadOptions.PreserveWhitespace`. (A reader made with default settings, as the clip
/// sidecar's is, keeps it; the engine reads only trimmed values of leaf elements, where the two
/// cannot be told apart.)
fn is_white_space(text: &str) -> bool {
    text.trim_matches([' ', '\t', '\r', '\n']).is_empty()
}

/// Replaces the predefined entities and character references of a stretch of text.
fn resolve_references(raw: &str) -> Result<String, XmlError> {
    if !raw.contains('&') {
        return Ok(raw.to_owned());
    }

    let mut resolved = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find('&') {
        resolved.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let Some(end) = after.find(';') else {
            return error("An entity reference is not terminated.");
        };
        let name = &after[..end];
        let character = match name {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let code = if let Some(hexadecimal) = name.strip_prefix("#x") {
                    u32::from_str_radix(hexadecimal, 16).ok()
                } else if let Some(decimal) = name.strip_prefix('#') {
                    decimal.parse::<u32>().ok()
                } else {
                    return error(format!("Reference to undeclared entity '{name}'."));
                };
                match code.and_then(char::from_u32) {
                    Some(character) if character != '\0' => character,
                    _ => return error(format!("'{name}' is an invalid character reference.")),
                }
            }
        };
        resolved.push(character);
        rest = &after[end + 1..];
    }

    resolved.push_str(rest);
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_elements_text_and_references() {
        let root = XElement::parse(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n<!-- note -->\n<VideoClip a='1'>\n  <Configuration>\n    <Status> ON </Status>\n    <Name>A &amp; B&#x21;<![CDATA[<x>]]></Name>\n    <Empty/>\n    <Blank>  </Blank>\n  </Configuration>\n</VideoClip>\n",
        )
        .unwrap();
        assert_eq!("VideoClip", root.local_name);
        assert_eq!(vec![("a".to_owned(), "1".to_owned())], root.attributes);
        let configuration = root.element("Configuration").unwrap();
        assert_eq!(4, configuration.elements().count());
        assert_eq!(" ON ", configuration.element("Status").unwrap().value());
        assert_eq!("A & B!<x>", configuration.element("Name").unwrap().value());
        assert_eq!("", configuration.element("Empty").unwrap().value());
        assert_eq!("", configuration.element("Blank").unwrap().value());
        assert!(configuration.element("Missing").is_none());
        // The value of an element with children is the text of all of them.
        assert_eq!(" ON A & B!<x>", configuration.value());
    }

    #[test]
    fn names_in_a_namespace_are_not_found_by_a_plain_name() {
        let root = XElement::parse("<a xmlns='urn:x' xmlns:p='urn:p'><b/><p:c/><d xmlns=''/></a>").unwrap();
        assert_eq!("urn:x", root.namespace_name);
        assert!(root.element("b").is_none());
        assert!(root.element("c").is_none());
        assert!(root.element("d").is_some());
    }

    #[test]
    fn refuses_what_the_dotnet_reader_refuses() {
        for text in [
            "",
            "plain",
            "<a>",
            "<a></b>",
            "<a/><b/>",
            "<a/>text",
            "<!DOCTYPE a [<!ENTITY e 'x'>]><a>&e;</a>",
            "<a>&unknown;</a>",
            "<a b=1/>",
            "<a b='1' b='2'/>",
            "<p:a/>",
            "<a><!-- -- --></a>",
            " <?xml version='1.0'?><a/>",
            "<!-- c --><?xml version='1.0'?><a/>",
        ] {
            assert!(XElement::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn loads_bytes_by_their_byte_order_mark() {
        let text = "<a>\u{e9}</a>";
        let mut utf8 = vec![0xEF, 0xBB, 0xBF];
        utf8.extend_from_slice(text.as_bytes());
        let mut utf16 = vec![0xFF, 0xFE];
        utf16.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        for bytes in [text.as_bytes().to_vec(), utf8, utf16] {
            assert_eq!("\u{e9}", XElement::load(&bytes).unwrap().value());
        }

        assert!(XElement::load(&[b'<', b'a', b'>', 0xFF, b'<', b'/', b'a', b'>']).is_err());
    }
}
