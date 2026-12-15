// CPU only. Translate local GFX10 fixtures with the production Wave32 backend.
fn main() {
    let mut args = std::env::args().skip(1);
    let label = args.next().unwrap();
    assert!(matches!(label.as_str(), "orig" | "guard"));
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_max_wave(32);
    for path in args {
        let input = std::fs::read(&path).unwrap();
        let shader = larp_shader::emit::translate(&input).expect("translation failed");
        let name = std::path::Path::new(&path).file_stem().unwrap().to_str().unwrap();
        println!("{name} {}", shader.dxil.len());
        std::fs::write(format!("diff-{label}-{name}.dxil"), shader.dxil).unwrap();
    }
}
