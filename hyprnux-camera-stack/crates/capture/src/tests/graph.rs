//! P1-P9: the graph walk and setup; P10-P13: sensors without a file, straight
//! on a CSI2 or through an unknown entity; P14: the machine's
//! recorded graph; P15: several colour sensors give one pick; P16: 10 bits
//! before 8.

use hyprnux_camera_stack_sensor::description::BusCode;
use hyprnux_camera_stack_sensor::units::Size;
use hyprnux_camera_stack_sensor::Catalog;
use hyprnux_camera_stack_uapi::media::{LINK_TYPE_DATA, LINK_TYPE_MASK, MEDIA_VERSION_V2_INDEX};
use hyprnux_camera_stack_uapi::subdev::{Route, MBUS_SGRBG10_1X10, ROUTE_ACTIVE};
use hyprnux_camera_stack_uapi::video::{
    FIELD_NONE, PIX_FMT_BAYER10, PIX_FMT_BAYER10P, PIX_FMT_SGRBG10, PIX_FMT_SGRBG10P,
};

use super::{bridge_without_sensor, catalog, full, infrared_file, platform};
use crate::fake::{BenchSensor, Event, FakeGraph, FakeKernel, Handle, Script, MEDIA_DEV};
use crate::graph::{self, Field, GraphError, Listed, ListedWhy, Opened, Path, Want};
use crate::kernel::{Errno, Kernel, Op, Topology};
use crate::trace::Trace;

type Started = Result<(Path, Opened<FakeKernel>), GraphError>;

struct Run {
    // Kept open as the daemon keeps it.
    _media: Handle,
    trace: Trace,
    result: Started,
}

fn start(kernel: &mut FakeKernel, catalog: &Catalog, size: Size, packed: bool) -> Run {
    let media = kernel.open_media(MEDIA_DEV).unwrap();
    let platform = platform(catalog);
    let mut topology = Topology::default();
    let mut trace = Trace::new();
    let want = Want {
        catalog,
        platform: &platform,
        size,
        packed,
    };
    let result = graph::start(kernel, &media, want, &mut topology, &mut trace);
    Run {
        _media: media,
        trace,
        result,
    }
}

fn fake(graph: FakeGraph, script: Script) -> FakeKernel {
    FakeKernel::new(graph, script)
}

fn names(path: &Path) -> [&str; 4] {
    [
        path.sensor.name.as_str(),
        path.bridge.as_ref().map_or("", |b| b.node.name.as_str()),
        path.csi2.name.as_str(),
        path.capture.name.as_str(),
    ]
}

/// The entities the fake was asked to open, in order.
fn opened(kernel: &FakeKernel) -> Vec<String> {
    kernel
        .log()
        .into_iter()
        .filter_map(|e| match e {
            Event::Call(Op::OpenSubdev | Op::OpenVideo, Some(name)) => Some(name),
            _ => None,
        })
        .collect()
}

const PATH: [&str; 4] = [
    "ov08x40 22-0036",
    "Intel CVS",
    "Intel IPU6 CSI2 4",
    "Intel IPU6 ISYS Capture 32",
];

#[test]
fn p1_the_colour_path_resolves_by_names_whatever_the_ids_and_bus() {
    let catalog = catalog();
    let mut ids = Vec::new();
    for (seed, sensor) in [(None, PATH[0]), (Some(7), "ov08x40 7-0036")] {
        let mut graph = FakeGraph::ipu6();
        if let Some(seed) = seed {
            graph.rename(PATH[0], sensor);
            graph.renumber(seed, 500);
        }
        let mut kernel = fake(graph, Script::default());
        let run = start(&mut kernel, &catalog, full(), false);
        let (path, _opened) = run.result.unwrap();
        assert_eq!(names(&path), [sensor, PATH[1], PATH[2], PATH[3]]);
        assert_eq!(
            path.listed,
            [Listed {
                entity: "hm1092 2-0024".into(),
                why: ListedWhy::Gazed
            }]
        );
        assert_eq!((path.csi2_sink, path.csi2_source), (0, 1));
        assert_eq!(
            path.bridge.as_ref().unwrap().file.as_deref(),
            Some("intel-cvs")
        );
        assert!(path.probed.is_none() && path.notes.is_empty());
        ids.push([
            path.sensor.entity,
            path.bridge.as_ref().unwrap().node.entity,
            path.csi2.entity,
            path.capture.entity,
        ]);
        println!(
            "P1: {} -> path {:?}, ids {:?}",
            sensor,
            names(&path),
            ids.last()
        );
    }
    assert_ne!(ids[0], ids[1], "the shuffle must change the ids");
}

#[test]
fn p2_sensors_and_bridges_without_a_fitting_file_are_never_opened() {
    // The IR sensor, with a file that says infrared: listed, never opened,
    // nor anything on its path; the colour start goes on.
    let mut with_ir = catalog();
    with_ir
        .load_sensor(
            std::path::Path::new("hm1092.yaml"),
            infrared_file("hm1092").as_bytes(),
        )
        .unwrap();
    let mut kernel = fake(FakeGraph::ipu6(), Script::default());
    let run = start(&mut kernel, &with_ir, full(), false);
    let (path, _opened) = run.result.unwrap();
    assert_eq!(
        path.listed,
        [Listed {
            entity: "hm1092 2-0024".into(),
            why: ListedWhy::Infrared
        }]
    );
    let opens = opened(&kernel);
    assert_eq!(opens, PATH, "only our path is opened");
    println!("P2: IR file loaded: opens {opens:?}");

    // The colour start concerned: refused naming the entity, 0 writes; a
    // sensor with no file is opened to read its driver, and one
    // whose driver lists no code is refused with the reason.
    let mut no_file = FakeGraph::ipu6();
    no_file.rename(PATH[0], "ov13b10 22-0036");
    let mut ov_infrared = catalog();
    ov_infrared
        .load_sensor(
            std::path::Path::new("ov08x40.yaml"),
            infrared_file("ov08x40").as_bytes(),
        )
        .unwrap();
    let mut refusing = catalog();
    refusing
        .load_bridge(
            std::path::Path::new("intel-cvs.yaml"),
            bridge_without_sensor().as_bytes(),
        )
        .unwrap();
    let cases: [(&str, FakeGraph, Catalog, &str, &[&str]); 3] = [
        (
            "sensor with no file, its driver lists no code",
            no_file,
            catalog(),
            "ov13b10 22-0036",
            &["ov13b10 22-0036"],
        ),
        (
            "sensor file says infrared",
            FakeGraph::ipu6(),
            ov_infrared,
            PATH[0],
            &[],
        ),
        (
            "bridge allow lacks the sensor",
            FakeGraph::ipu6(),
            refusing,
            "Intel CVS",
            &[],
        ),
    ];
    for (case, graph, catalog, entity, opens) in cases {
        let mut kernel = fake(graph, Script::default());
        let run = start(&mut kernel, &catalog, full(), false);
        let error = run.result.unwrap_err().to_string();
        assert!(error.contains(entity), "{case}: {error}");
        assert_eq!(opened(&kernel), opens, "{case}");
        assert_eq!(kernel.mutating_calls(), 0, "{case}");
        assert_eq!(kernel.live(), 1, "{case}: only the media node stays open");
        println!("P2: {case}: refused \"{error}\", opens {opens:?}, 0 mutating calls");
    }

    // An entity no bridge file names: passed through with the sensor's own
    // modes, and one note.
    let mut no_bridge = catalog();
    no_bridge.remove_bridge("intel-cvs");
    let mut kernel = fake(FakeGraph::ipu6(), Script::default());
    let run = start(&mut kernel, &no_bridge, full(), false);
    let (path, _opened) = run.result.unwrap();
    assert_eq!(names(&path), PATH);
    assert_eq!(path.bridge.as_ref().unwrap().file, None);
    assert_eq!(
        path.notes,
        ["Intel CVS: no bridge file names it; passed through with the sensor's own modes"]
    );
    check_trace(&kernel, &path, &run.trace);
    println!(
        "P2: bridge with no file: passed through, note {:?}",
        path.notes
    );
}

#[test]
fn p3_a_graph_unlike_the_description_is_refused_at_the_entity_and_pad() {
    type Edit = fn(&mut FakeGraph);
    let cases: [(&str, Edit, &str); 8] = [
        (
            "no data link from the sensor source pad",
            |g| g.remove_links_from(PATH[0], 0),
            "ov08x40 22-0036, pad 0: no data link",
        ),
        (
            "an upstream link disabled",
            |g| g.set_link_flags("Intel CVS", 1, 0),
            "Intel CVS, pad 1: the data link is disabled",
        ),
        (
            "the CVS linked to a CSI2 the pattern does not name",
            |g| g.rename("Intel IPU6 CSI2 4", "Other CSI2 4"),
            "Other CSI2 4, pad 0: the platform's CSI2 pattern",
        ),
        (
            "no capture link from the CSI2",
            |g| g.remove_links_from("Intel IPU6 CSI2 4", 1),
            "Intel IPU6 CSI2 4, pad 1: no data link to a capture node",
        ),
        (
            "a missing subdev interface",
            |g| g.remove_interface("Intel CVS"),
            "Intel CVS: no device node",
        ),
        (
            "a missing video interface",
            |g| g.remove_interface(PATH[3]),
            "Intel IPU6 ISYS Capture 32: no device node",
        ),
        (
            "SINK and SOURCE swapped on a pad",
            |g| g.swap_pad("Intel CVS", 0),
            "Intel CVS, pad 0: the link ends on a pad that is not a sink",
        ),
        (
            "media_version below 4.19",
            |g| g.info.media_version = MEDIA_VERSION_V2_INDEX - 1,
            "media_version 0x412ff is below 4.19",
        ),
    ];
    let catalog = catalog();
    for (case, edit, expected) in cases {
        let mut graph = FakeGraph::ipu6();
        edit(&mut graph);
        let mut kernel = fake(graph, Script::default());
        let run = start(&mut kernel, &catalog, full(), false);
        let error = run.result.unwrap_err().to_string();
        assert!(error.contains(expected), "{case}: {error}");
        assert_eq!(kernel.mutating_calls(), 0, "{case}");
        // Several colour sensors are picked from, never refused (P15).
        assert_eq!(opened(&kernel), [] as [&str; 0], "{case}");
        println!("P3: {case}: \"{error}\", 0 mutating calls");
    }
}

#[test]
fn p4_a_size_outside_the_files_is_refused_with_no_call_after_the_walk() {
    let catalog = catalog();
    for (w, h) in [(1928, 1088), (1920, 1080), (3856, 2160)] {
        let mut kernel = fake(FakeGraph::ipu6(), Script::default());
        let run = start(&mut kernel, &catalog, Size::new(w, h).unwrap(), false);
        let Err(GraphError::Size { .. }) = run.result else {
            panic!("{w}x{h} must be refused");
        };
        // open media, device info, one walk: nothing after.
        assert_eq!(kernel.all_calls(), 3, "{w}x{h}");
        assert_eq!(kernel.calls(Op::Topology), 1);
        println!("P4: {w}x{h} refused, 0 kernel calls after the walk");
    }
}

#[test]
fn p5_formats_are_set_and_read_back_field_by_field() {
    let catalog = catalog();
    for (packed, pixelformat, stride, image) in [
        (false, PIX_FMT_SGRBG10, 7744, 16_850_944),
        (true, PIX_FMT_SGRBG10P, 4820, 10_488_320),
    ] {
        let mut kernel = fake(FakeGraph::ipu6(), Script::default());
        let run = start(&mut kernel, &catalog, full(), packed);
        let (path, opened) = run.result.unwrap();
        let f = opened.format;
        assert_eq!(
            (f.width, f.height, f.pixelformat, f.field),
            (3856, 2176, pixelformat, FIELD_NONE)
        );
        assert_eq!((f.bytesperline, f.sizeimage), (stride, image));
        assert_eq!(kernel.calls(Op::SetFormat), 4);
        assert_eq!(kernel.calls(Op::GetFormat), 4);
        let (bridge, b) = (
            opened.bridge.as_ref().unwrap(),
            path.bridge.as_ref().unwrap(),
        );
        for (subdev, pad) in [
            (&opened.sensor, path.sensor_source),
            (bridge, b.sink),
            (bridge, b.source),
            (&opened.csi2, path.csi2_sink),
        ] {
            let held = kernel.subdev_format(subdev, pad, None).unwrap();
            assert_eq!(
                (held.width, held.height, held.code, held.field),
                (3856, 2176, MBUS_SGRBG10_1X10, FIELD_NONE)
            );
        }
        println!("P5: packed {packed}: 3856x2176 {pixelformat:#x} field {FIELD_NONE}, stride {}, image {}", f.bytesperline, f.sizeimage);
    }
    let places = [
        ("Intel CVS", Some(1)),
        ("Intel IPU6 CSI2 4", Some(0)),
        (PATH[3], None),
    ];
    for (entity, pad) in places {
        for field in [Field::Code, Field::Width, Field::Height, Field::Field] {
            let script = Script {
                alter: Some((entity.to_owned(), pad, field)),
                ..Script::default()
            };
            let mut kernel = fake(FakeGraph::ipu6(), script);
            let run = start(&mut kernel, &catalog, full(), false);
            let Err(GraphError::Format {
                place, field: got, ..
            }) = run.result
            else {
                panic!("{entity} {pad:?} {field} must be refused");
            };
            let expected = if pad.is_none() && field == Field::Code {
                Field::PixelFormat
            } else {
                field
            };
            assert_eq!(
                (place.entity.as_str(), place.pad, got),
                (entity, pad, expected)
            );
            assert_eq!(kernel.live(), 1, "the refused start closed everything");
        }
        println!(
            "P5: {entity} {pad:?}: code, width, height and field alterations refused at that place"
        );
    }
}

/// P6 on one finished start: one SETUP_LINK, every mutating call traced
/// once and naming an entity of our path.
fn check_trace(kernel: &FakeKernel, path: &Path, trace: &Trace) {
    assert_eq!(kernel.calls(Op::SetupLink), 1);
    assert_eq!(trace.count(Op::SetupLink), 1);
    assert_eq!(trace.written(), kernel.mutating_calls());
    let mut ids = vec![path.sensor.entity];
    ids.extend(path.bridge.as_ref().map(|b| b.node.entity));
    ids.extend([path.csi2.entity, path.capture.entity]);
    let ours = names(path);
    let mut trace = trace.clone();
    for record in trace.drain() {
        assert!(ids.contains(&record.entity), "{record:?}");
        assert_eq!(record.errno, None);
        if record.op == Op::SetupLink {
            assert_eq!((record.entity, record.detail), (path.csi2.entity, 1));
        }
    }
    for event in kernel.log() {
        if let Event::Call(op, name) = event {
            if op.mutates() {
                let name = name.unwrap();
                assert!(
                    !name.is_empty() && ours.contains(&name.as_str()),
                    "{op:?} on {name}"
                );
            }
        }
    }
}

#[test]
fn p6_one_link_and_a_trace_of_our_path_only() {
    let catalog = catalog();
    let mut kernel = fake(FakeGraph::ipu6(), Script::default());
    let run = start(&mut kernel, &catalog, full(), false);
    let (path, _opened) = run.result.unwrap();
    check_trace(&kernel, &path, &run.trace);
    println!(
        "P6: SETUP_LINK {}, mutating calls {} = trace records {}",
        kernel.calls(Op::SetupLink),
        kernel.mutating_calls(),
        run.trace.written()
    );
}

#[test]
fn p7_routing_only_on_a_streams_capable_csi2_and_only_when_absent() {
    let catalog = catalog();
    let ours = Route::new(0, 0, 1, 0, ROUTE_ACTIVE);
    let cases = [
        ("no CAP_STREAMS", false, None, [0, 0, 0]),
        ("streams, route absent", true, None, [1, 1, 1]),
        ("streams, route present", true, Some(ours), [1, 1, 0]),
    ];
    for (case, streams, preset, counts) in cases {
        let script = Script {
            streams,
            preset_routes: preset
                .map(|r| ("Intel IPU6 CSI2 4".to_owned(), r))
                .into_iter()
                .collect(),
            ..Script::default()
        };
        let mut kernel = fake(FakeGraph::ipu6(), script);
        let run = start(&mut kernel, &catalog, full(), false);
        let (path, opened) = run.result.unwrap();
        assert_eq!(opened.streams, streams);
        let got = [
            kernel.calls(Op::ClientCap),
            kernel.calls(Op::GetRouting),
            kernel.calls(Op::SetRouting),
        ];
        assert_eq!(got, counts, "{case}");
        for event in kernel.log() {
            if let Event::Call(Op::ClientCap | Op::GetRouting | Op::SetRouting, name) = event {
                assert_eq!(name.as_deref(), Some("Intel IPU6 CSI2 4"), "{case}");
            }
        }
        check_trace(&kernel, &path, &run.trace);
        println!("P7: {case}: S_CLIENT_CAP, G_ROUTING, S_ROUTING = {got:?}");
    }
}

#[test]
fn p8_the_lock_spans_the_writes_and_a_held_lock_refuses_at_once() {
    let catalog = catalog();
    let mut kernel = fake(FakeGraph::ipu6(), Script::default());
    let run = start(&mut kernel, &catalog, full(), false);
    let (_path, _opened) = run.result.unwrap();
    let log = kernel.log();
    let at = |want: &dyn Fn(&Event) -> bool| log.iter().position(want).unwrap();
    let last = |want: &dyn Fn(&Event) -> bool| log.iter().rposition(want).unwrap();
    let locked = at(&|e| matches!(e, Event::Call(Op::LockGraph, _)));
    let first_write = at(&|e| matches!(e, Event::Call(op, _) if op.mutates()));
    let last_read_back = last(&|e| matches!(e, Event::Call(Op::GetFormat | Op::Topology, _)));
    let unlocked = at(&|e| matches!(e, Event::Unlocked));
    assert!(locked < first_write && last_read_back < unlocked);
    println!("P8: lock at call {locked}, first write {first_write}, last read back {last_read_back}, unlock {unlocked}");

    let script = Script {
        lock_busy: true,
        ..Script::default()
    };
    let mut kernel = fake(FakeGraph::ipu6(), script);
    let run = start(&mut kernel, &catalog, full(), false);
    assert_eq!(run.result.unwrap_err(), GraphError::Busy);
    assert_eq!(kernel.mutating_calls(), 0);
    assert_eq!(opened(&kernel), Vec::<String>::new());
    println!("P8: lock held elsewhere: busy, 0 mutating calls, 0 opens");
}

#[test]
fn p9_a_reenumeration_is_walked_again_and_no_old_id_is_used() {
    let catalog = catalog();
    let mut kernel = fake(FakeGraph::ipu6(), Script::default());
    let first = start(&mut kernel, &catalog, full(), false);
    let (before, old) = first.result.unwrap();
    kernel.reenumerate(99);
    // A handle from before the re-enumeration is gone.
    let stale = kernel.subdev_format(&old.csi2, before.csi2_sink, None);
    assert_eq!(stale.map_err(|e| e.errno), Err(Errno::NODEV));
    drop(old);
    let second = start(&mut kernel, &catalog, full(), false);
    let (after, _opened) = second.result.unwrap();
    assert_eq!(names(&after), names(&before));
    assert_ne!(after.csi2.entity, before.csi2.entity);
    assert_eq!(after.topology_version, before.topology_version + 1);
    assert_eq!(kernel.stale_ids(), 0);
    assert_eq!(kernel.calls(Op::SetupLink), 2);
    println!(
        "P9: version {} -> {}, CSI2 id {} -> {}, calls with an old id 0",
        before.topology_version, after.topology_version, before.csi2.entity, after.csi2.entity
    );
}

/// The bench's sensor `name` ([`BenchSensor::preset`]).
fn bench(name: &str) -> BenchSensor {
    BenchSensor::preset(name).unwrap()
}

/// gazed's sensor was never opened, nor anything on its path.
fn gazed_untouched(kernel: &FakeKernel) {
    let opens = opened(kernel);
    for never in [
        "hm1092 17-0024",
        "Intel IPU6 CSI2 1",
        "Intel IPU6 ISYS Capture 8",
    ] {
        assert!(
            !opens.iter().any(|o| o == never),
            "{never} opened: {opens:?}"
        );
    }
}

#[test]
fn p10_a_sensor_with_no_file_straight_on_a_csi2_is_described_from_its_driver() {
    let catalog = catalog();
    let graph = FakeGraph::ipu6_bench(&[bench("unknown")]);
    let mut kernel = fake(graph, Script::default());
    // The OV08X40's size is asked: the described sensor streams its full mode.
    let run = start(&mut kernel, &catalog, full(), false);
    let (path, started) = run.result.unwrap();
    assert_eq!(
        names(&path),
        [
            "xx2000 5-0010",
            "",
            "Intel IPU6 CSI2 0",
            "Intel IPU6 ISYS Capture 0"
        ]
    );
    assert_eq!(path.links.len(), 2);
    assert_eq!(path.sensor_file, "xx2000");
    // Mounted at 180 degrees: the flips are set, and the order read again
    // after them is BGGR (RGGB flipped both ways).
    assert!(path.flipped);
    let probed = path.probed.as_ref().unwrap();
    let modes: Vec<(String, u32, u32, BusCode)> = probed
        .description
        .modes()
        .iter()
        .map(|m| {
            (
                m.id().as_str().to_owned(),
                m.size().w(),
                m.size().h(),
                m.bus_code(),
            )
        })
        .collect();
    assert_eq!(
        modes,
        [
            ("m2000x1500".to_owned(), 2000, 1500, BusCode::Sbggr10),
            ("m1000x750".to_owned(), 1000, 750, BusCode::Sbggr10)
        ]
    );
    let f = started.format;
    assert_eq!(
        (f.width, f.height, f.pixelformat, f.bytesperline),
        (2000, 1500, PIX_FMT_BAYER10[0], 4032)
    );
    assert_eq!(
        path.listed,
        [Listed {
            entity: "hm1092 17-0024".into(),
            why: ListedWhy::Gazed
        }]
    );
    assert!(
        path.notes[0].starts_with(
            "xx2000 5-0010: no sensor file names it; described from its driver as xx2000"
        ),
        "{:?}",
        path.notes
    );
    // The survey under the lock: the flips once, each size set once, then
    // the start's own formats (sensor and CSI2).
    assert_eq!(kernel.calls(Op::LockGraph), 1);
    assert_eq!(kernel.calls(Op::SetControls), 1);
    assert_eq!(kernel.calls(Op::SetFormat), 4);
    let log = kernel.log();
    let locked = log
        .iter()
        .position(|e| matches!(e, Event::Call(Op::LockGraph, _)))
        .unwrap();
    let first_open = log
        .iter()
        .position(|e| matches!(e, Event::Call(Op::OpenSubdev, _)))
        .unwrap();
    assert!(locked < first_open, "the survey runs under the lock");
    check_trace(&kernel, &path, &run.trace);
    gazed_untouched(&kernel);
    // The described sensor is a catalog entry for the daemon's reads.
    assert!(graph::with_probed(&catalog, &path)
        .sensor("xx2000")
        .is_some());
    println!(
        "P10: xx2000 straight on CSI2 0, no bridge: {}x{} {:#x}, notes {:?}",
        f.width, f.height, f.pixelformat, path.notes
    );
}

#[test]
fn p11_a_mono_sensor_is_never_taken_and_the_front_one_wins_without_files() {
    let catalog = catalog();
    // A mono sensor saying front and a colour one: the colour one.
    let graph = FakeGraph::ipu6_bench(&[bench("mono"), bench("unknown")]);
    let mut kernel = fake(graph, Script::default());
    let run = start(&mut kernel, &catalog, full(), false);
    let (path, _started) = run.result.unwrap();
    assert_eq!(path.sensor.name, "xx2000 5-0010");
    assert!(path.listed.contains(&Listed {
        entity: "xx0100 6-0010".into(),
        why: ListedWhy::Mono
    }));
    check_trace(&kernel, &path, &run.trace);
    gazed_untouched(&kernel);
    println!("P11: mono and colour: {:?}", path.listed);

    // The mono sensor alone: refused with each sensor's reason, no write.
    let mut kernel = fake(FakeGraph::ipu6_bench(&[bench("mono")]), Script::default());
    let run = start(&mut kernel, &catalog, full(), false);
    let error = run.result.unwrap_err();
    assert!(matches!(error, GraphError::NoSensor { .. }), "{error}");
    let error = error.to_string();
    assert!(
        error.contains("xx0100 6-0010 (monochrome codes only)")
            && error.contains("hm1092 17-0024 (gazed's infrared sensor)"),
        "{error}"
    );
    assert_eq!(kernel.mutating_calls(), 0);
    assert_eq!(kernel.live(), 1, "the refused start closed everything");
    gazed_untouched(&kernel);
    println!("P11: mono alone: \"{error}\"");

    // Two colour sensors without a file: the one whose driver says front.
    let graph = FakeGraph::ipu6_bench(&[bench("unknown"), bench("ov02e10")]);
    let mut kernel = fake(graph, Script::default());
    let run = start(&mut kernel, &catalog, full(), false);
    let (path, started) = run.result.unwrap();
    assert_eq!(
        names(&path)[0..3],
        ["ov02e10 3-0010", "", "Intel IPU6 CSI2 3"]
    );
    assert!(path.listed.contains(&Listed {
        entity: "xx2000 5-0010".into(),
        why: ListedWhy::NotChosen
    }));
    assert!(path
        .notes
        .iter()
        .any(|n| n == "ov02e10 3-0010: chosen among 2 colour sensors (its driver says front)"));
    let f = started.format;
    assert_eq!(
        (f.width, f.height, f.pixelformat),
        (1928, 1088, PIX_FMT_BAYER10[2])
    );
    check_trace(&kernel, &path, &run.trace);
    gazed_untouched(&kernel);
    println!("P11: two without a file: {} chosen", path.sensor.name);
}

#[test]
fn p12_a_sensor_with_a_file_wins_and_the_others_are_never_opened() {
    let catalog = catalog();
    // Its driver says front, so the sensor without a file is never read
    // (opened once for that, then for the start).
    let mut with_file = bench("unknown");
    with_file.entity = "ov08x40 5-0036".into();
    with_file.orientation = Some(crate::fake::bench::FRONT);
    let graph = FakeGraph::ipu6_bench(&[bench("ov02e10"), with_file]);
    let mut kernel = fake(graph, Script::default());
    let run = start(&mut kernel, &catalog, full(), false);
    let (path, started) = run.result.unwrap();
    assert_eq!(
        names(&path),
        [
            "ov08x40 5-0036",
            "",
            "Intel IPU6 CSI2 0",
            "Intel IPU6 ISYS Capture 0"
        ]
    );
    assert!(path.probed.is_none() && !path.flipped);
    assert_eq!(
        path.notes,
        ["ov08x40 5-0036: chosen among 2 colour sensors (a file and its driver says front)"]
    );
    assert!(path.listed.contains(&Listed {
        entity: "ov02e10 3-0010".into(),
        why: ListedWhy::NoFile
    }));
    assert_eq!(
        opened(&kernel),
        [
            "ov08x40 5-0036",
            "ov08x40 5-0036",
            "Intel IPU6 CSI2 0",
            "Intel IPU6 ISYS Capture 0"
        ]
    );
    assert_eq!(started.format.pixelformat, PIX_FMT_SGRBG10);
    check_trace(&kernel, &path, &run.trace);
    println!("P12: the file's sensor straight on CSI2 0, the other never opened");
}

#[test]
fn p13_an_entity_no_bridge_file_names_passes_the_sensor_modes_with_a_note() {
    let catalog = catalog();
    let mut through = bench("unknown");
    through.through = Some("acme retimer".into());
    let mut kernel = fake(FakeGraph::ipu6_bench(&[through]), Script::default());
    let run = start(&mut kernel, &catalog, full(), true);
    let (path, started) = run.result.unwrap();
    assert_eq!(
        names(&path),
        [
            "xx2000 5-0010",
            "acme retimer",
            "Intel IPU6 CSI2 0",
            "Intel IPU6 ISYS Capture 0"
        ]
    );
    assert_eq!(path.bridge.as_ref().unwrap().file, None);
    assert_eq!(path.links.len(), 3);
    assert!(path.notes.iter().any(|n| n
        == "acme retimer: no bridge file names it; passed through with the sensor's own modes"));
    let f = started.format;
    assert_eq!(
        (f.width, f.pixelformat, f.bytesperline),
        (2000, PIX_FMT_BAYER10P[0], 2500)
    );
    assert_eq!(kernel.calls(Op::SetFormat), 2 + 4);
    check_trace(&kernel, &path, &run.trace);
    println!("P13: passed through: {:?}", path.notes);
}

/// The data links of `graph` by names: (source, pad, sink, pad, flags).
fn data_links(graph: &FakeGraph) -> Vec<(String, u32, String, u32, u32)> {
    let t = &graph.topology;
    let pad = |id: u32| {
        let pad = t.pads.iter().find(|p| p.id == id).unwrap();
        let entity = t.entities.iter().find(|e| e.id == pad.entity).unwrap();
        (entity.name.clone(), pad.index)
    };
    let mut links: Vec<_> = t
        .links
        .iter()
        .filter(|l| l.flags & LINK_TYPE_MASK == LINK_TYPE_DATA)
        .map(|l| {
            let ((from, from_pad), (to, to_pad)) = (pad(l.source), pad(l.sink));
            (from, from_pad, to, to_pad, l.flags)
        })
        .collect();
    links.sort();
    links
}

/// The machine's own graph: `media-ctl -p` as recorded
/// on 2026-11-19 at 02:04 (`tests/data/media-ctl-2026-11-19.txt`, a copy
/// of `real/logs/D1-gain-512/graph-after.txt`), read from the file with
/// nothing opened. It is the fixture's graph, names and links alike, and
/// the survey takes the OV08X40 behind the CVS with its file, gazed's
/// hm1092 left alone, and opens no sub-device.
#[test]
fn p14_the_machine_s_recorded_graph_gives_today_s_path() {
    let text = include_str!("../../tests/data/media-ctl-2026-11-19.txt");
    let recorded = FakeGraph::from_media_ctl(text).unwrap();
    let fixture = FakeGraph::ipu6_named("ov08x40 18-0036");
    let entities = |graph: &FakeGraph| {
        let mut all: Vec<String> = graph
            .topology
            .entities
            .iter()
            .map(|e| e.name.clone())
            .collect();
        all.sort();
        all
    };
    assert_eq!(entities(&recorded), entities(&fixture));
    assert_eq!(data_links(&recorded), data_links(&fixture));
    assert_eq!(
        (recorded.info.driver.as_str(), recorded.info.media_version),
        ("intel-ipu6", 0x0007_0304)
    );
    let catalog = catalog();
    let mut kernel = fake(recorded, Script::default());
    let media = kernel.open_media(MEDIA_DEV).unwrap();
    let mut topology = Topology::default();
    let mut trace = Trace::new();
    let platform = platform(&catalog);
    let path = graph::survey(
        &mut kernel,
        &media,
        (&catalog, &platform),
        &mut topology,
        &mut trace,
    )
    .unwrap();
    assert_eq!(
        names(&path),
        [
            "ov08x40 18-0036",
            "Intel CVS",
            "Intel IPU6 CSI2 4",
            "Intel IPU6 ISYS Capture 32"
        ]
    );
    assert_eq!(path.sensor_file, "ov08x40");
    assert_eq!(
        path.listed,
        [Listed {
            entity: "hm1092 17-0024".into(),
            why: ListedWhy::Gazed
        }]
    );
    assert!(path.probed.is_none() && path.notes.is_empty());
    assert!(opened(&kernel).is_empty(), "{:?}", opened(&kernel));
    assert_eq!(kernel.calls(Op::LockGraph), 0);
    println!(
        "P14: the machine's graph: path {:?}, file {}, left alone {:?}, opened {:?}",
        names(&path),
        path.sensor_file,
        path.listed,
        opened(&kernel)
    );
}

/// A bench sensor renamed `entity` (a name the catalog's ov08x40 file
/// matches when it is `ov08x40 <bus>-0036`), on CSI2 `csi2`, with its
/// driver's orientation.
fn placed(name: &str, entity: &str, csi2: u32, orientation: i64) -> BenchSensor {
    let mut sensor = bench(name);
    sensor.entity = entity.into();
    sensor.csi2 = csi2;
    sensor.orientation = Some(orientation);
    sensor
}

/// The colour sensor is picked, never refused: a file
/// whose driver says front, then a front one, then one with a file, then
/// the lowest entity id. The others are listed with their reason, one
/// note names the pick and why, and gazed's hm1092 is never opened.
#[test]
fn p15_several_colour_sensors_give_one_pick_never_a_refusal() {
    use crate::fake::bench::{EXTERNAL, FRONT};
    let catalog = catalog();
    let cases = [
        (
            "two files, neither front: the lowest entity id",
            vec![
                placed("unknown", "ov08x40 7-0036", 2, EXTERNAL),
                placed("unknown", "ov08x40 5-0036", 0, EXTERNAL),
            ],
            "ov08x40 7-0036",
            "ov08x40 5-0036",
            "the lowest entity id",
        ),
        (
            "two files, the second front: the front one",
            vec![
                placed("unknown", "ov08x40 7-0036", 2, EXTERNAL),
                placed("unknown", "ov08x40 5-0036", 0, FRONT),
            ],
            "ov08x40 5-0036",
            "ov08x40 7-0036",
            "a file and its driver says front",
        ),
        (
            "a file not front, a front one without: the front one",
            vec![
                placed("unknown", "ov08x40 5-0036", 0, EXTERNAL),
                bench("ov02e10"),
            ],
            "ov02e10 3-0010",
            "ov08x40 5-0036",
            "its driver says front",
        ),
        (
            "a file not front, one without, not front: the file",
            vec![
                placed("unknown", "ov08x40 5-0036", 0, EXTERNAL),
                placed("ov02e10", "ov02e10 3-0010", 3, EXTERNAL),
            ],
            "ov08x40 5-0036",
            "ov02e10 3-0010",
            "it has a file",
        ),
    ];
    for (case, sensors, chosen, other, why) in cases {
        let mut kernel = fake(FakeGraph::ipu6_bench(&sensors), Script::default());
        let run = start(&mut kernel, &catalog, full(), false);
        let (path, _started) = run
            .result
            .unwrap_or_else(|e| panic!("{case}: refused: {e}"));
        assert_eq!(path.sensor.name, chosen, "{case}");
        assert!(
            path.listed.contains(&Listed {
                entity: other.into(),
                why: ListedWhy::NotChosen
            }),
            "{case}: {:?}",
            path.listed
        );
        assert!(path.listed.contains(&Listed {
            entity: "hm1092 17-0024".into(),
            why: ListedWhy::Gazed
        }));
        let picked = format!("{chosen}: chosen among 2 colour sensors ({why})");
        assert_eq!(
            path.notes.iter().filter(|n| **n == picked).count(),
            1,
            "{case}: {:?}",
            path.notes
        );
        check_trace(&kernel, &path, &run.trace);
        gazed_untouched(&kernel);
        println!("P15: {case}: {chosen}; {picked}");
    }
}

/// A sensor offering 8-bit and 10-bit codes is described at 10 bits;
/// with 8-bit codes only, at 8 bits.
#[test]
fn p16_ten_bits_are_preferred_to_eight() {
    let catalog = catalog();
    for (codes, bits) in [
        (vec![BusCode::Sgbrg8, BusCode::Sgbrg10], 10),
        (vec![BusCode::Sgbrg8], 8),
    ] {
        let mut sensor = bench("unknown8");
        sensor.codes = codes.clone();
        let mut kernel = fake(FakeGraph::ipu6_bench(&[sensor]), Script::default());
        let run = start(&mut kernel, &catalog, full(), false);
        let (path, _started) = run.result.unwrap();
        let probed = path.probed.as_ref().unwrap();
        let depths: Vec<u8> = probed
            .description
            .modes()
            .iter()
            .map(|m| m.bus_code().bits())
            .collect();
        assert!(
            !depths.is_empty() && depths.iter().all(|&d| d == bits),
            "{codes:?}: {depths:?}"
        );
        println!("P16: {codes:?}: modes at {depths:?} bits");
    }
}

/// The `ov08x40-direct` bench: the OV08X40 its shipped file names, on CSI2 4
/// with no bridge in the path; the start goes through with the file's
/// description and the whole mode.
#[test]
fn p17_the_ov08x40_straight_on_the_receiver_has_no_bridge_and_its_file() {
    let catalog = catalog();
    let mut kernel = fake(
        FakeGraph::ipu6_bench(&[bench("ov08x40-direct")]),
        Script::default(),
    );
    let run = start(&mut kernel, &catalog, full(), false);
    let (path, started) = run.result.unwrap();
    assert_eq!(
        names(&path),
        [
            "ov08x40 22-0036",
            "",
            "Intel IPU6 CSI2 4",
            "Intel IPU6 ISYS Capture 32"
        ]
    );
    assert!(path.bridge.is_none() && path.probed.is_none());
    assert_eq!(path.sensor_file, "ov08x40");
    let f = started.format;
    assert_eq!((f.width, f.height), (3856, 2176));
    gazed_untouched(&kernel);
    println!("P17: the OV08X40 with no bridge streams from its file");
}
