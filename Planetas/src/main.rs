
// main.rs
// Ejecuta un renderer por CPU (software) con raymarching de SDF.
// Renderiza 3 "shaders" de cuerpos celestes sin texturas ni materiales:
//  [1] Estrella (sol)
//  [2] Planeta rocoso
//  [3] Gigante gaseoso (con opción de anillos)

// Controles:
//   1 / 2 / 3 : Cambiar shader activo (estrella / rocoso / gaseoso)
//   R         : Alterna anillos (en el gaseoso)
//   M         : Alterna luna (en el rocoso y gaseoso)
//   SPACE     : Alterna rotación del planeta
//   T         : Alterna traslación (órbita simple)
//   ESC       : Salir
//


use minifb::{Key, KeyRepeat, Window, WindowOptions};
use std::f32::consts::PI;
use std::time::Instant;

const WIDTH: usize = 720;   
const HEIGHT: usize = 405;

#[derive(Clone, Copy, Debug, Default)]
struct Vec3 { x: f32, y: f32, z: f32 }

impl Vec3 {
    #[inline] fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline] fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline] fn had(self, o: Self) -> Self { Self::new(self.x * o.x, self.y * o.y, self.z * o.z) }
    #[inline] fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline] fn length(self) -> f32 { self.dot(self).sqrt() }
    #[inline] fn norm(self) -> Self { let l = self.length(); if l > 0.0 { self.mul(1.0 / l) } else { self } }
    #[inline] fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
}

#[inline] fn clamp(x: f32, a: f32, b: f32) -> f32 { x.max(a).min(b) }
#[inline] fn mix(a: f32, b: f32, t: f32) -> f32 { a * (1.0 - t) + b * t }
#[inline] fn mix3(a: Vec3, b: Vec3, t: f32) -> Vec3 { Vec3::new(mix(a.x, b.x, t), mix(a.y, b.y, t), mix(a.z, b.z, t)) }
#[inline] fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
#[inline] fn fract(x: f32) -> f32 { x - x.floor() }

// Paleta de Inigo Quilez: a + b*cos(2π(c*x + d))
fn palette(t: f32, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Vec3 {
    let two_pi = 2.0 * PI;
    Vec3::new(
        a.x + b.x * (two_pi * (c.x * t + d.x)).cos(),
        a.y + b.y * (two_pi * (c.y * t + d.y)).cos(),
        a.z + b.z * (two_pi * (c.z * t + d.z)).cos(),
    )
}

// Hash + ruido de valor 3D
fn hash31(p: Vec3) -> f32 {
    let h = p.x * 127.1 + p.y * 311.7 + p.z * 74.7;
    fract((h.sin() * 43758.5453123))
}

fn noise3(mut p: Vec3) -> f32 {
    let i = Vec3::new(p.x.floor(), p.y.floor(), p.z.floor());
    p = Vec3::new(fract(p.x), fract(p.y), fract(p.z));

    let u = Vec3::new(
        p.x * p.x * (3.0 - 2.0 * p.x),
        p.y * p.y * (3.0 - 2.0 * p.y),
        p.z * p.z * (3.0 - 2.0 * p.z),
    );

    let n000 = hash31(i);
    let n100 = hash31(Vec3::new(i.x + 1.0, i.y, i.z));
    let n010 = hash31(Vec3::new(i.x, i.y + 1.0, i.z));
    let n110 = hash31(Vec3::new(i.x + 1.0, i.y + 1.0, i.z));
    let n001 = hash31(Vec3::new(i.x, i.y, i.z + 1.0));
    let n101 = hash31(Vec3::new(i.x + 1.0, i.y, i.z + 1.0));
    let n011 = hash31(Vec3::new(i.x, i.y + 1.0, i.z + 1.0));
    let n111 = hash31(Vec3::new(i.x + 1.0, i.y + 1.0, i.z + 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);

    mix(nxy0, nxy1, u.z)
}

fn fbm(mut p: Vec3, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    let mut amp = 0.5;
    let mut f = 0.0;
    for _ in 0..octaves {
        f += amp * noise3(p);
        p = p.mul(lacunarity);
        amp *= gain;
    }
    f
}

fn fbm_ridged(mut p: Vec3, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    let mut amp = 0.5;
    let mut f = 0.0;
    for _ in 0..octaves {
        let n = 1.0 - (noise3(p) * 2.0 - 1.0).abs();
        f += amp * n * n;
        p = p.mul(lacunarity);
        amp *= gain;
    }
    f
}

// Matrices de rotación simples
fn rot_y(p: Vec3, a: f32) -> Vec3 {
    let (s, c) = a.sin_cos();
    Vec3::new(c * p.x + s * p.z, p.y, -s * p.x + c * p.z)
}

fn rot_x(p: Vec3, a: f32) -> Vec3 {
    let (s, c) = a.sin_cos();
    Vec3::new(p.x, c * p.y - s * p.z, s * p.y + c * p.z)
}

// SDFs y escena -----------------------------------------------------------
#[derive(Clone, Copy, Debug)]
struct Hit {
    dist: f32,
    mat_id: i32, // 1=planeta/estrella, 2=anillo, 3=luna
}

fn sdf_sphere(p: Vec3, r: f32) -> f32 { p.length() - r }

// Anillo tipo toro "plano" alrededor del eje Y (antes de tilt):
// R = radio central, t = grosor
fn sdf_ring(mut p: Vec3, tilt_x: f32, tilt_y: f32, r: f32, t: f32) -> f32 {
    // inclinamos el plano del anillo
    p = rot_x(p, tilt_x);
    p = rot_y(p, tilt_y);
    let qx = (p.x * p.x + p.z * p.z).sqrt().abs() - r;
    (qx * qx + p.y * p.y).sqrt() - t
}

// Devuelve la mínima distancia y el id del objeto más cercano
fn scene_sdf(p: Vec3, has_ring: bool, has_moon: bool, tsec: f32, orbit: bool) -> Hit {
    let planet_r = 1.0;

    // Traslación (órbita simple en XZ)
    let mut pp = p;
    if orbit {
        pp = pp.sub(Vec3::new(
            1.5 * (0.3 * tsec).sin(),
            0.0,
            1.5 * (0.3 * tsec).cos(),
        ));
    }

    // Esfera base del planeta
    let d_planet = sdf_sphere(pp, planet_r);
    let mut hit = Hit {
        dist: d_planet,
        mat_id: 1,
    };

    // Anillo (rotando junto al planeta)
    if has_ring {
        let pr = rot_y(pp, 0.25 * tsec); // rotación del anillo sincronizada
        let d_ring = sdf_ring(pr, 0.4, 0.3, 1.7, 0.06);
        if d_ring < hit.dist {
            hit = Hit {
                dist: d_ring,
                mat_id: 2,
            };
        }
    }

    // Luna (orbitando)
    if has_moon {
        let moon_center = Vec3::new(
            2.2 * (0.6 * tsec).cos(),
            0.45 * (0.9 * tsec).sin(),
            2.2 * (0.6 * tsec).sin(),
        );
        let d_moon = sdf_sphere(p.sub(moon_center), 0.28);
        if d_moon < hit.dist {
            hit = Hit {
                dist: d_moon,
                mat_id: 3,
            };
        }
    }

    hit
}


fn normal(p: Vec3, eps: f32, obj_id: i32, has_ring: bool, has_moon: bool, tsec: f32, orbit: bool) -> Vec3 {
    // Para la normal, derivamos el SDF del objeto específico
    let dx = Vec3::new(eps, 0.0, 0.0);
    let dy = Vec3::new(0.0, eps, 0.0);
    let dz = Vec3::new(0.0, 0.0, eps);

    let f = |q: Vec3| -> f32 {
        match obj_id {
            1 => {
                let planet_r = 1.0;
                let mut qq = q;
                if orbit { qq = qq.sub(Vec3::new(1.5 * (0.3 * tsec).sin(), 0.0, 1.5 * (0.3 * tsec).cos())); }
                sdf_sphere(qq, planet_r)
            }
            2 => {
                let mut qq = q;
                if orbit { qq = qq.sub(Vec3::new(1.5 * (0.3 * tsec).sin(), 0.0, 1.5 * (0.3 * tsec).cos())); }
                sdf_ring(qq, 0.4, 0.3, 1.7, 0.06)
            }
            3 => {
                let moon_center = Vec3::new(2.2 * (0.6 * tsec).cos(), 0.45 * (0.9 * tsec).sin(), 2.2 * (0.6 * tsec).sin());
                sdf_sphere(q.sub(moon_center), 0.28)
            }
            _ => 0.0,
        }
    };

    Vec3::new(
        f(p.add(dx)) - f(p.sub(dx)),
        f(p.add(dy)) - f(p.sub(dy)),
        f(p.add(dz)) - f(p.sub(dz)),
    ).norm()
}

// Cámara simple -----------------------------------------------------------
struct Camera { ro: Vec3, fwd: Vec3, right: Vec3, up: Vec3 }

fn make_camera(time: f32) -> Camera {
    let ro = Vec3::new(0.0, 0.0, 3.5);
    let look_at = Vec3::new(0.0, 0.0, 0.0);
    let fwd = look_at.sub(ro).norm();
    let tmp = Vec3::new(0.0, 1.0, 0.0);
    let right = fwd.cross(tmp).norm();
    let up = right.cross(fwd).norm();
    Camera { ro, fwd, right, up }
}

// Conversión color vec3 [0,1] a u32 0x00RRGGBB (minifb)
fn to_u32(c: Vec3) -> u32 {
    let r = (clamp(c.x, 0.0, 1.0) * 255.0) as u32;
    let g = (clamp(c.y, 0.0, 1.0) * 255.0) as u32;
    let b = (clamp(c.z, 0.0, 1.0) * 255.0) as u32;
    (r << 16) | (g << 8) | b
}

// Sombreadores (capas de color) ------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode { Star, Rocky, GasGiant }

fn shade_star(p_hit: Vec3, n: Vec3, rd: Vec3, tsec: f32, rotating: bool) -> Vec3 {
    // Capa 0: coordenadas rotadas para animación superficial
    let mut q = p_hit;
    if rotating { q = rot_y(q, 0.7 * tsec); }

    // Capa 1: gradiente radial "calor" (paleta fuego IQ)
    let heat = 0.55 + 0.45 * (q.y * 2.2 + fbm(q.mul(6.0), 4, 2.0, 0.5) * 1.8 + 0.7 * tsec).sin();
    let fire = palette(
        heat,
        Vec3::new(0.9, 0.6, 0.2),
        Vec3::new(0.5, 0.4, 0.3),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(0.0, 0.1, 0.2),
    );

    // Capa 2: granulación solar (fbm)
    let gran = fbm(q.mul(18.0), 4, 2.0, 0.5);
    let gran_boost = mix3(fire.mul(0.8), fire.mul(1.2), gran);

    // Capa 3: oscilación/pulsación
    let pulse = 0.85 + 0.15 * (tsec * 3.1 + fbm(q.mul(8.0), 3, 2.0, 0.5) * 6.0).sin();

    // Capa 4: oscurecimiento de limbo (limb darkening) por ángulo de visión
    let mu = clamp(n.dot(rd.mul(-1.0)), 0.0, 1.0);
    let limb = mix(0.5, 1.0, mu);

    gran_boost.mul(pulse * limb)
}

fn shade_rocky(p_hit: Vec3, n: Vec3, rd: Vec3, tsec: f32, rotating: bool) -> Vec3 {
    let mut q = p_hit;
    if rotating { q = rot_y(q, 0.4 * tsec); }

    // Coordenadas esféricas aproximadas
    let lat = (q.y).asin() / (PI / 2.0); // [-1,1]

    // Capa 1: base rocosa
    let rock_base = Vec3::new(0.36, 0.24, 0.18);
    let rock_dark = Vec3::new(0.22, 0.15, 0.12);
    let base = mix3(rock_dark, rock_base, 0.6 + 0.4 * fbm(q.mul(3.5), 4, 2.0, 0.5));

    // Capa 2: continents / placas con fbm y threshold
    let cont = smoothstep(0.35, 0.65, fbm(q.mul(2.2), 5, 2.0, 0.5));
    let cont_col = Vec3::new(0.42, 0.32, 0.20);
    let with_cont = mix3(base, cont_col, cont);

    // Capa 3: montañas "ridged"
    let rid = fbm_ridged(q.mul(8.0), 4, 2.0, 0.55);
    let mountains = mix3(with_cont, with_cont.mul(1.4), rid);

    // Capa 4: casquetes polares (hielo)
    let caps = smoothstep(0.75, 0.92, lat.abs());
    let ice = mix3(mountains, Vec3::new(0.9, 0.92, 0.95), caps * 0.9);

    // Luz difusa simple
    let light = Vec3::new(0.6, 0.8, 0.7).norm();
    let lambert = 0.4 + 0.6 * clamp(n.dot(light), 0.0, 1.0);
    ice.mul(lambert)
}

fn shade_gas_giant(p_hit: Vec3, n: Vec3, rd: Vec3, tsec: f32, rotating: bool) -> Vec3 {
    let mut q = p_hit;
    if rotating { q = rot_y(q, 0.25 * tsec); }

    // latitud: y en [-1,1]
    let lat = q.y;

    // Capa 1: bandas latitudinales
    let band_freq = 14.0;
    let band = 0.5 + 0.5 * (band_freq * lat + fbm(q.mul(3.0), 4, 2.0, 0.5) * 2.2 + tsec * 0.6).sin();
    let band_col = palette(
        band,
        Vec3::new(0.85, 0.83, 0.78),  // crema
        Vec3::new(0.25, 0.20, 0.15),  // contraste
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(0.0, 0.15, 0.55),   // desplaza a azules/naranjas
    );

    // Capa 2: turbulencia fina
    let turb = fbm(q.mul(10.0), 4, 2.0, 0.5);
    let with_turb = mix3(band_col.mul(0.9), band_col.mul(1.1), turb);

    // Capa 3: gran mancha (tormenta) en cierto ángulo
    let sdir = Vec3::new(0.8, 0.05, 0.6).norm();
    let spot = smoothstep(0.35, 0.0, (1.0 - n.dot(sdir)).abs());
    let storm = mix3(with_turb, Vec3::new(1.05, 0.6, 0.3), spot * 0.8);

    // Capa 4: sombreado difuso
    let light = Vec3::new(-0.3, 0.8, 0.5).norm();
    let lambert = 0.35 + 0.65 * clamp(n.dot(light), 0.0, 1.0);
    storm.mul(lambert)
}

fn shade_ring(p_hit: Vec3, tsec: f32, rotating: bool) -> (Vec3, f32) {
    // Giramos coordenadas del anillo para animarlo visualmente también
    let mut q = p_hit;
    if rotating { q = rot_y(q, 0.25 * tsec); }
    // Volvemos a aplicar los tilts para el espacio del anillo
    q = rot_y(rot_x(q, 0.4), 0.3);

    // Distancia radial en el plano del anillo
    let u = (q.x * q.x + q.z * q.z).sqrt();

    // Bandas procedurales
    let bands = 0.5 + 0.5 * (u * 90.0).sin();
    let modn = fbm(Vec3::new(u * 6.0 + tsec * 0.1, q.y * 3.0, 0.0), 3, 2.0, 0.5);
    let t = clamp(bands * 0.7 + modn * 0.3, 0.0, 1.0);

    // Color base de polvo/ hielo
    let col = mix3(Vec3::new(0.85, 0.82, 0.8), Vec3::new(0.55, 0.52, 0.5), t);

    // Alpha semitransparente: más transparente hacia fuera y entre bandas
    let radial = smoothstep(1.35, 1.9, u) * (1.0 - smoothstep(1.9, 2.2, u));
    let alpha = clamp(0.18 + 0.22 * radial * (0.6 + 0.4 * t), 0.05, 0.38);

    (col, alpha)
}

fn shade_moon(p_hit: Vec3, n: Vec3) -> Vec3 {
    let rock = Vec3::new(0.6, 0.6, 0.62);
    let pits = fbm_ridged(p_hit.mul(9.0), 4, 2.0, 0.55);
    let c = mix3(rock.mul(0.8), rock.mul(1.1), pits);
    let light = Vec3::new(0.6, 0.7, 0.9).norm();
    c.mul(0.35 + 0.65 * clamp(n.dot(light), 0.0, 1.0))
}

// Raymarching -------------------------------------------------------------
fn raymarch(
    ro: Vec3,
    rd: Vec3,
    max_steps: i32,
    max_dist: f32,
    eps: f32,
    mode: Mode,
    has_ring: bool,
    has_moon: bool,
    tsec: f32,
    rotating: bool,
    orbit: bool,
) -> Vec3 {
    let mut t = 0.0f32;
    let mut accum = Vec3::new(0.0, 0.0, 0.0);
    let mut accum_a = 0.0f32; // alpha acumulado para transparencia del anillo

    for _ in 0..max_steps {
        let p = ro.add(rd.mul(t));
        let h = scene_sdf(p, has_ring, has_moon, tsec, orbit);

        if h.dist < eps {
            let n = normal(p, eps * 4.0, h.mat_id, has_ring, has_moon, tsec, orbit);

            // Centro planetario para coords locales
            let mut planet_center = Vec3::new(0.0, 0.0, 0.0);
            if orbit {
                planet_center = Vec3::new(
                    1.5 * (0.3 * tsec).sin(),
                    0.0,
                    1.5 * (0.3 * tsec).cos(),
                );
            }
            let p_local = p.sub(planet_center);

            match h.mat_id {
                2 => {
                    // anillo semitransparente: acumulamos y seguimos raymarching
                    let (c, a) = shade_ring(p_local, tsec, rotating);
                    let contrib = c.mul((1.0 - accum_a) * a);
                    accum = accum.add(contrib);
                    accum_a = clamp(accum_a + (1.0 - accum_a) * a, 0.0, 1.0);
                    t += 0.02; // avanzar a través del anillo
                    continue;
                }
                3 => {
                    // luna (opaca)
                    let c = shade_moon(p_local, n);
                    return accum.add(c.mul(1.0 - accum_a));
                }
                _ => {
                    // planeta o estrella (opacos)
                    let c = match mode {
                        Mode::Star => shade_star(p_local, n, rd, tsec, rotating),
                        Mode::Rocky => shade_rocky(p_local, n, rd, tsec, rotating),
                        Mode::GasGiant => shade_gas_giant(p_local, n, rd, tsec, rotating),
                    };
                    return accum.add(c.mul(1.0 - accum_a));
                }
            }
        }

        t += h.dist;
        if t > max_dist {
            break;
        }
    }

    // Fondo estelar simple
    let bg = 0.05 + 0.95 * (0.5 + 0.5 * rd.y).powf(2.0);
    let space = Vec3::new(0.02, 0.02, 0.05).mul(bg);
    accum.add(space.mul(1.0 - accum_a))
}


fn main() {
    let mut window = Window::new(
        "Shader Lab (Rust + minifb) — 1:Estrella (sin luna/anillos)  2:Rocoso (M:Luna)  3:Gaseoso (R:Anillos) | SPACE:Rot  T:Traslación  ESC:Salir",
        WIDTH,
        HEIGHT,
        WindowOptions {
            resize: false,
            scale: minifb::Scale::X1,
            ..WindowOptions::default()
        },
    ).expect("No se pudo crear la ventana");

    let start = Instant::now();
    let mut buffer: Vec<u32> = vec![0; WIDTH * HEIGHT];

    let mut mode = Mode::Star;
    let mut has_ring = false;   // anillos solo para gaseoso (inicia OFF en estrella/rocoso)
    let mut has_moon = false;   // luna solo para rocoso (inicia OFF en estrella/gaseoso)
    let mut rotating = true;
    let mut orbit = false;

    while window.is_open() && !window.is_key_down(Key::Escape) {
        let tsec = start.elapsed().as_secs_f32();
        let cam = make_camera(tsec);

        // Teclas (edge-triggered, API nueva de minifb devuelve Vec<Key>)
        for k in window.get_keys_pressed(KeyRepeat::No) {
            match k {
                // Cambio de modo + configuración de anillos/luna acorde a reglas
                Key::Key1 => { // Estrella: sin anillos ni luna
                    mode = Mode::Star;
                    has_ring = false;
                    has_moon = false;
                }
                Key::Key2 => { // Rocoso: con luna, sin anillos
                    mode = Mode::Rocky;
                    has_ring = false;
                    has_moon = true; // puedes alternar con 'M'
                }
                Key::Key3 => { // Gaseoso: con anillos, sin luna
                    mode = Mode::GasGiant;
                    has_ring = true;  // puedes alternar con 'R'
                    has_moon = false;
                }
                // Toggles condicionados por modo
                Key::R => { if mode == Mode::GasGiant { has_ring = !has_ring; } }
                Key::M => { if mode == Mode::Rocky { has_moon = !has_moon; } }
                Key::Space => rotating = !rotating,
                Key::T => orbit = !orbit,
                _ => {}
            }
        }

        // Proyección pinhole
        let fov = 50.0f32.to_radians();
        let aspect = WIDTH as f32 / HEIGHT as f32;
        let scale = (fov * 0.5).tan();

        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let ndc_x = ((x as f32 + 0.5) / WIDTH as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / HEIGHT as f32) * 2.0;
                let px = ndc_x * aspect * scale;
                let py = ndc_y * scale;

                let rd = cam.fwd.add(cam.right.mul(px)).add(cam.up.mul(py)).norm();
                let col = raymarch(
                    cam.ro,
                    rd,
                    128,
                    20.0,
                    0.001,
                    mode,
                    has_ring,
                    has_moon,
                    tsec,
                    rotating,
                    orbit,
                );
                buffer[y * WIDTH + x] = to_u32(col);
            }
        }

        window.update_with_buffer(&buffer, WIDTH, HEIGHT).unwrap();
    }
}
