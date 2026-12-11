fn main() {
    println!("cargo:rerun-if-changed=capabilities");
    println!("cargo:rerun-if-changed=permissions");
    println!("cargo:rerun-if-changed=tauri.conf.json");

    // A release build reads only the top-level capability files. The nested
    // dev capability grants http://localhost:3000 the shell bridge, and a
    // recursive glob would ship that grant in the app people install.
    let attributes = if std::env::var("PROFILE").ok().as_deref() == Some("release") {
        tauri_build::Attributes::new().capabilities_path_pattern("./capabilities/*.json")
    } else {
        tauri_build::Attributes::new()
    };
    let attributes = attributes.app_manifest(
        tauri_build::AppManifest::new().commands(&[
            "desktop_get_state",
            "desktop_update_preferences",
            "desktop_sync_remote_state",
            "desktop_show_control_center",
            "desktop_open_main_window",
            "desktop_check_for_updates",
            "desktop_install_update",
            "desktop_open_external_url",
            "desktop_clear_deep_links",
        ]),
    );

    tauri_build::try_build(attributes).expect("failed to build Xcelsior desktop bindings");
}
