fn main() {
    #[cfg(feature = "pymod")]
    pyo3_build_config::add_extension_module_link_args();
}
