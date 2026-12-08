use std::io::Write;

use super::{Truth, simulate};
use crate::epoch::{Options, points, read, tangent_plane};

const TRUTH: Truth = Truth {
    ra: 123.4,
    dec: -45.6,
    values: [0.7, -1.3, 2.5, -12.0, 7.5],
    ref_epoch: 2017.5,
};

#[test]
fn tangent_plane_of_small_offsets() {
    let (xi, eta) = tangent_plane(10.0 + 1e-6 / 60f64.to_radians().cos(), 60.0 + 2e-6, 10.0, 60.0);
    assert!((xi - 3.6).abs() < 1e-6, "{xi}");
    assert!((eta - 7.2).abs() < 1e-6, "{eta}");
    assert_eq!(tangent_plane(10.0, 60.0, 10.0, 60.0), (0.0, 0.0));
}

#[test]
fn moving_references_matches_one_reference() {
    // The same exact star, with each transit about its own reference or about the catalogue.
    let shifted = points(&simulate(TRUTH, 40, 50.0, 0.0, 1), TRUTH.ra, TRUTH.dec, Options::default());
    let fixed = points(&simulate(TRUTH, 40, 0.0, 0.0, 1), TRUTH.ra, TRUTH.dec, Options::default());
    assert_eq!(shifted.len(), 360);
    for (a, b) in shifted.w.iter().zip(&fixed.w) {
        assert!((a - b).abs() < 1e-6, "{a} {b}");
    }
}

#[test]
fn per_transit_means() {
    let ccds = simulate(TRUTH, 30, 20.0, 0.3, 2);
    let options = Options { per_transit: true, ..Options::default() };
    let p = points(&ccds, TRUTH.ra, TRUTH.dec, options);
    assert_eq!(p.len(), 30);
    // Nine equal errors of 0.3 mas.
    assert!((p.error[0] - 0.1).abs() < 1e-12);
    let first: Vec<_> = ccds.iter().filter(|c| c.transit_id == 0).collect();
    #[allow(clippy::cast_precision_loss)]
    let mean_time = first.iter().map(|c| c.time).sum::<f64>() / first.len() as f64;
    assert!((p.time[0] - mean_time).abs() < 1e-9);
}

#[test]
fn excess_noise_in_quadrature() {
    let mut ccds = simulate(TRUTH, 10, 0.0, 0.3, 3);
    for c in &mut ccds {
        c.excess_noise = 0.4;
    }
    let p = points(&ccds, TRUTH.ra, TRUTH.dec, Options { excess_noise: true, ..Options::default() });
    assert!((p.error[0] - 0.5).abs() < 1e-12);
}

#[test]
fn reads_every_row_and_selects_the_used() {
    let path = std::env::temp_dir().join("gaia_orbits_epoch_test.csv");
    let mut f = std::fs::File::create(&path).unwrap();
    writeln!(f, "source_id,transit_id,ra0,dec0,agis_source_excess_noise,parallax_factor_al,ccd,obs_time_tcb,scan_pos_angle,centroid_pos_al,centroid_pos_error_al,used_by_agis_al").unwrap();
    writeln!(f, "7,100,10.5,-3.25,0.2,0.4,0,86400000000000,90.0,1.5,0.3,0").unwrap();
    writeln!(f, "7,100,10.5,-3.25,0.2,0.4,1,86400000000000,90.0,1.25,0.3,1").unwrap();
    writeln!(f, "7,100,10.5,-3.25,0.2,0.4,2,86400000000000,90.0,,0.3,1").unwrap();
    writeln!(f, "7,101,10.5,-3.25,0.2,0.4,1,172800000000000,-90.0,2.5,0.25,1").unwrap();
    drop(f);
    let all = read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    // The row with no position is skipped; the one AGIS did not use is kept
    // and flagged, and left out of the points by default.
    assert_eq!(all.len(), 3);
    assert!(!all[0].used_by_agis && all[0].strip == Some(0) && all[0].proc_flags.is_none());
    assert_eq!(points(&all, 10.5, -3.25, Options::default()).len(), 2);
    let ccds: Vec<_> = all.into_iter().filter(|c| c.used_by_agis).collect();
    assert_eq!(ccds[0].transit_id, 100);
    assert!((ccds[0].time - 1.0).abs() < 1e-15);
    assert!((ccds[0].scan_angle - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
    assert_eq!(ccds[0].w, 1.25);
    assert_eq!(ccds[1].excess_noise, 0.2);
    assert!((ccds[1].time - 2.0).abs() < 1e-15);
}

#[test]
fn dr4_selection_follows_the_pipeline() {
    use crate::epoch::dr4_selection;
    // Six transits of nine astrometric-field CCDs.
    let mut ccds = simulate(TRUTH, 6, 0.0, 0.1, 3);
    // Spread evenly within each transit: sigma_MAD = 0.03, none beyond 3 of it.
    for (j, c) in ccds.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let spread = 0.01 * ((j % 9) as f64 - 4.0);
        c.w = c.time + spread;
    }
    let transit = |k: usize| ccds[9 * k].transit_id;
    let (first, second) = (transit(0), transit(1));
    // In the first: one CCD far off, and one with a flag the pipeline keeps.
    ccds[4].w += 50.0;
    ccds[5].proc_flags = Some(8192);
    // In the second: five flagged, which leaves four, too few for a transit.
    for c in &mut ccds[9..14] {
        c.proc_flags = Some(512);
    }
    // A sky-mapper CCD in the third.
    ccds[18].strip = Some(0);
    let kept = dr4_selection(&ccds);
    assert!(!kept.iter().any(|c| c.w - c.time > 40.0), "the outlier is clipped");
    assert!(kept.iter().all(|c| c.transit_id != second), "the short transit is dropped");
    assert!(kept.iter().all(|c| c.strip != Some(0) && matches!(c.proc_flags, Some(0 | 8192))));
    assert_eq!(kept.iter().filter(|c| c.transit_id == first).count(), 8);
    assert_eq!(kept.len(), 8 + 8 + 9 * 3);
    // Without it, every CCD AGIS used.
    assert_eq!(points(&ccds, TRUTH.ra, TRUTH.dec, Options::default()).len(), 54);
    let dr4 = Options { dr4: true, per_transit: true, ..Options::default() };
    assert_eq!(points(&ccds, TRUTH.ra, TRUTH.dec, dr4).len(), 5);
}

#[test]
fn nss_flags_select_exactly_the_ccds_a_solution_used() {
    use crate::epoch::{nss_selection, read_nss_flags};
    let ccds = simulate(TRUTH, 3, 0.0, 0.1, 4);
    let (a, b, c) = (ccds[0].transit_id, ccds[9].transit_id, ccds[18].transit_id);
    let path = std::env::temp_dir().join("gaia_orbits_nss_flags_test.csv");
    let mut f = std::fs::File::create(&path).unwrap();
    writeln!(f, "solution_id,solution_type,transit_id,al_used,al_ccd_used").unwrap();
    // As DR4 writes them, every solution shares the solution_id: an SB1
    // first, without astrometry; then the orbit; then an alternative orbit
    // that used every CCD of every transit.
    writeln!(f, "9,SB1,{a},0,").unwrap();
    writeln!(f, "9,Orbital,{a},1,0111111110").unwrap();
    writeln!(f, "9,Orbital,{b},0,0111111111").unwrap();
    writeln!(f, "9,Orbital,{c},1,0101010101").unwrap();
    for t in [a, b, c] {
        writeln!(f, "9,OrbitalAlternative,{t},1,0111111111").unwrap();
    }
    drop(f);
    let usage = read_nss_flags(&path, None).unwrap().unwrap();
    assert_eq!(read_nss_flags(&path, Some("Orbital")).unwrap().unwrap(), usage, "the first orbit");
    assert!(read_nss_flags(&path, Some("SB1")).unwrap().is_none(), "no along-scan flags");
    let alternative = read_nss_flags(&path, Some("OrbitalAlternative")).unwrap().unwrap();
    assert_eq!(nss_selection(&ccds, &alternative).len(), 27, "its own flags, not the orbit's");
    std::fs::remove_file(&path).unwrap();
    let kept = nss_selection(&ccds, &usage);
    // The simulation's CCDs are AF1 to AF9 (strips 1 to 9): transit a keeps
    // AF1 to AF8, b (not used) none, c AF1, AF3, AF5, AF7, AF9.
    assert_eq!(kept.iter().filter(|x| x.transit_id == a).count(), 8);
    assert_eq!(kept.iter().filter(|x| x.transit_id == b).count(), 0);
    let odd: Vec<u8> = kept.iter().filter(|x| x.transit_id == c).filter_map(|x| x.strip).collect();
    assert_eq!(odd, vec![1, 3, 5, 7, 9]);
}
