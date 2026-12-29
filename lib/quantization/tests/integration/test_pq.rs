#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::time::Duration;

    use common::ambient;
    use quantization::encoded_storage::TestEncodedStorageBuilder;
    use quantization::encoded_vectors::{DistanceType, EncodedVectors, VectorParameters};
    use quantization::encoded_vectors_pq::{self, EncodedVectorsPQ};
    use rand::{RngExt, SeedableRng};

    use crate::metrics::{dot_similarity, l1_similarity, l2_similarity};
    use crate::scoring::ScorePoint;

    const VECTORS_COUNT: usize = 513;
    const VECTOR_DIM: usize = 65;
    const ERROR: f32 = VECTOR_DIM as f32 * 0.05;

    #[test]
    fn test_pq_dot() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }
        let query: Vec<_> = (0..VECTOR_DIM).map(|_| rng.random()).collect();

        let vector_parameters = VectorParameters {
            dim: VECTOR_DIM,
            deprecated_count: None,
            distance_type: DistanceType::Dot,
            invert: false,
        };
        let quantized_vector_size =
            encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
        let encoded = EncodedVectorsPQ::encode(
            vector_data.iter(),
            std::iter::repeat_n(true, VECTORS_COUNT),
            TestEncodedStorageBuilder::new(None, quantized_vector_size),
            &vector_parameters,
            1,
            1,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
        let query_u8 = encoded.encode_query(&query);

        let _scope = ambient::test_guard();
        for (index, vector) in vector_data.iter().enumerate() {
            let score = encoded.score_point(&query_u8, index as u32);
            let orginal_score = dot_similarity(&query, vector);
            assert!((score - orginal_score).abs() < ERROR);
        }
    }

    #[test]
    fn test_pq_l2() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }
        let query: Vec<_> = (0..VECTOR_DIM).map(|_| rng.random()).collect();

        let vector_parameters = VectorParameters {
            dim: VECTOR_DIM,
            deprecated_count: None,
            distance_type: DistanceType::L2,
            invert: false,
        };
        let quantized_vector_size =
            encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
        let encoded = EncodedVectorsPQ::encode(
            vector_data.iter(),
            std::iter::repeat_n(true, VECTORS_COUNT),
            TestEncodedStorageBuilder::new(None, quantized_vector_size),
            &vector_parameters,
            1,
            1,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
        let query_u8 = encoded.encode_query(&query);

        let _scope = ambient::test_guard();
        for (index, vector) in vector_data.iter().enumerate() {
            let score = encoded.score_point(&query_u8, index as u32);
            let orginal_score = l2_similarity(&query, vector);
            assert!((score - orginal_score).abs() < ERROR);
        }
    }

    #[test]
    fn test_pq_l1() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }
        let query: Vec<_> = (0..VECTOR_DIM).map(|_| rng.random()).collect();

        let vector_parameters = VectorParameters {
            dim: VECTOR_DIM,
            deprecated_count: None,
            distance_type: DistanceType::L1,
            invert: false,
        };
        let quantized_vector_size =
            encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
        let encoded = EncodedVectorsPQ::encode(
            vector_data.iter(),
            std::iter::repeat_n(true, VECTORS_COUNT),
            TestEncodedStorageBuilder::new(None, quantized_vector_size),
            &vector_parameters,
            1,
            1,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
        let query_u8 = encoded.encode_query(&query);

        let _scope = ambient::test_guard();
        for (index, vector) in vector_data.iter().enumerate() {
            let score = encoded.score_point(&query_u8, index as u32);
            let orginal_score = l1_similarity(&query, vector);
            assert!((score - orginal_score).abs() < ERROR);
        }
    }

    #[test]
    fn test_pq_dot_inverted() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }
        let query: Vec<_> = (0..VECTOR_DIM).map(|_| rng.random()).collect();

        let vector_parameters = VectorParameters {
            dim: VECTOR_DIM,
            deprecated_count: None,
            distance_type: DistanceType::Dot,
            invert: true,
        };
        let quantized_vector_size =
            encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
        let encoded = EncodedVectorsPQ::encode(
            vector_data.iter(),
            std::iter::repeat_n(true, VECTORS_COUNT),
            TestEncodedStorageBuilder::new(None, quantized_vector_size),
            &vector_parameters,
            1,
            1,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
        let query_u8 = encoded.encode_query(&query);

        let _scope = ambient::test_guard();
        for (index, vector) in vector_data.iter().enumerate() {
            let score = encoded.score_point(&query_u8, index as u32);
            let orginal_score = -dot_similarity(&query, vector);
            assert!((score - orginal_score).abs() < ERROR);
        }
    }

    #[test]
    fn test_pq_l2_inverted() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }
        let query: Vec<_> = (0..VECTOR_DIM).map(|_| rng.random()).collect();

        let vector_parameters = VectorParameters {
            dim: VECTOR_DIM,
            deprecated_count: None,
            distance_type: DistanceType::L2,
            invert: true,
        };
        let quantized_vector_size =
            encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
        let encoded = EncodedVectorsPQ::encode(
            vector_data.iter(),
            std::iter::repeat_n(true, VECTORS_COUNT),
            TestEncodedStorageBuilder::new(None, quantized_vector_size),
            &vector_parameters,
            1,
            1,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
        let query_u8 = encoded.encode_query(&query);

        let _scope = ambient::test_guard();
        for (index, vector) in vector_data.iter().enumerate() {
            let score = encoded.score_point(&query_u8, index as u32);
            let orginal_score = -l2_similarity(&query, vector);
            assert!((score - orginal_score).abs() < ERROR);
        }
    }

    #[test]
    fn test_pq_l1_inverted() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }
        let query: Vec<_> = (0..VECTOR_DIM).map(|_| rng.random()).collect();

        let vector_parameters = VectorParameters {
            dim: VECTOR_DIM,
            deprecated_count: None,
            distance_type: DistanceType::L1,
            invert: true,
        };
        let quantized_vector_size =
            encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
        let encoded = EncodedVectorsPQ::encode(
            vector_data.iter(),
            std::iter::repeat_n(true, VECTORS_COUNT),
            TestEncodedStorageBuilder::new(None, quantized_vector_size),
            &vector_parameters,
            1,
            1,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
        let query_u8 = encoded.encode_query(&query);

        let _scope = ambient::test_guard();
        for (index, vector) in vector_data.iter().enumerate() {
            let score = encoded.score_point(&query_u8, index as u32);
            let orginal_score = -l1_similarity(&query, vector);
            assert!((score - orginal_score).abs() < ERROR);
        }
    }

    #[test]
    fn test_pq_dot_internal() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }

        let vector_parameters = VectorParameters {
            dim: VECTOR_DIM,
            deprecated_count: None,
            distance_type: DistanceType::Dot,
            invert: false,
        };
        let quantized_vector_size =
            encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
        let encoded = EncodedVectorsPQ::encode(
            vector_data.iter(),
            std::iter::repeat_n(true, VECTORS_COUNT),
            TestEncodedStorageBuilder::new(None, quantized_vector_size),
            &vector_parameters,
            1,
            1,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();

        let _scope = ambient::test_guard();
        for i in 1..VECTORS_COUNT {
            let score = encoded.score_internal(0, i as u32);
            let orginal_score = dot_similarity(&vector_data[0], &vector_data[i]);
            assert!((score - orginal_score).abs() < ERROR);
        }
    }

    #[test]
    fn test_pq_dot_inverted_internal() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }

        let vector_parameters = VectorParameters {
            dim: VECTOR_DIM,
            deprecated_count: None,
            distance_type: DistanceType::Dot,
            invert: true,
        };
        let quantized_vector_size =
            encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
        let encoded = EncodedVectorsPQ::encode(
            vector_data.iter(),
            std::iter::repeat_n(true, VECTORS_COUNT),
            TestEncodedStorageBuilder::new(None, quantized_vector_size),
            &vector_parameters,
            1,
            1,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();

        let _scope = ambient::test_guard();
        for i in 1..VECTORS_COUNT {
            let score = encoded.score_internal(0, i as u32);
            let orginal_score = -dot_similarity(&vector_data[0], &vector_data[i]);
            assert!((score - orginal_score).abs() < ERROR);
        }
    }

    // ignore this test because it requires long time
    // this test should be started separately of with `--test-threads=1` flag
    // because `num_threads::num_threads()` is used to check that all encode threads finished
    #[ignore]
    #[test]
    fn test_encode_panic() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut vector_data: Vec<Vec<_>> = vec![];
        for _ in 0..VECTORS_COUNT {
            vector_data.push((0..VECTOR_DIM).map(|_| rng.random()).collect());
        }

        for i in 0.. {
            let counter = AtomicUsize::new(0);
            let panic_index = i * VECTORS_COUNT / 3;

            let start_num_threads = num_threads::num_threads();
            let vector_data = vector_data.clone();

            let vector_parameters = VectorParameters {
                dim: VECTOR_DIM,
                deprecated_count: None,
                distance_type: DistanceType::Dot,
                invert: false,
            };
            let quantized_vector_size =
                encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);

            let result = std::thread::spawn(move || {
                EncodedVectorsPQ::encode(
                    vector_data.iter().inspect(|_| {
                        let cnt = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if cnt == panic_index {
                            panic!("test panic")
                        }
                        if cnt > panic_index {
                            // after panic add start sleeping to simulate large amount of data
                            std::thread::sleep(Duration::from_micros(100));
                        }
                    }),
                    std::iter::repeat_n(true, VECTORS_COUNT),
                    TestEncodedStorageBuilder::new(None, quantized_vector_size),
                    &vector_parameters,
                    1,
                    5,
                    None,
                    &AtomicBool::new(false),
                )
                .unwrap()
            })
            .join();

            if result.is_ok() {
                // no panic, panic_index is too big, all panic cases are handled
                return;
            }

            // some time required to finish encoding threads
            std::thread::sleep(Duration::from_millis(50));

            // check that all threads are finished
            assert_eq!(num_threads::num_threads(), start_num_threads);

            println!("Finished iteration {i}");
        }
    }

    /// Batched `score_points` (both contiguous-run and scattered paths) must reproduce
    /// per-point `score_point` bit-exactly across distances, inversions, dimensions
    /// above and below the L1 tiling threshold, and varied offset patterns.
    #[test]
    fn test_pq_score_points_matches_score_point() {
        let vectors_count = 300usize;
        for (distance_type, invert) in [
            (DistanceType::Dot, false),
            (DistanceType::Cosine, false),
            (DistanceType::L2, true),
            (DistanceType::L1, true),
        ] {
            for dim in [16usize, 32, 33, 48, 65, 96] {
                let mut rng = rand::rngs::StdRng::seed_from_u64(42 + dim as u64);
                let vector_data: Vec<Vec<f32>> = (0..vectors_count)
                    .map(|_| (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect())
                    .collect();
                let query: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();

                let vector_parameters = VectorParameters {
                    dim,
                    deprecated_count: None,
                    distance_type,
                    invert,
                };
                let quantized_vector_size =
                    encoded_vectors_pq::get_quantized_vector_size(&vector_parameters, 1);
                let encoded = EncodedVectorsPQ::encode(
                    vector_data.iter(),
                    std::iter::repeat_n(true, vectors_count),
                    TestEncodedStorageBuilder::new(None, quantized_vector_size),
                    &vector_parameters,
                    1,
                    1,
                    None,
                    &AtomicBool::new(false),
                )
                .unwrap();
                let encoded_query = encoded.encode_query(&query);

                let _scope = ambient::test_guard();
                let expected: Vec<f32> = (0..vectors_count as u32)
                    .map(|id| encoded.score_point(&encoded_query, id))
                    .collect();

                let patterns: Vec<(&str, Vec<u32>)> = vec![
                    ("empty", Vec::new()),
                    ("single", vec![7]),
                    ("small_7", vec![19, 3, 100, 42, 0, 299, 17]),
                    ("contiguous_16", (10..26).collect()),
                    ("contiguous_64", (0..64).collect()),
                    ("contiguous_130", (5..135).collect()),
                    ("descending_65", (0..65).rev().collect()),
                    (
                        "scattered_32",
                        (0..32)
                            .map(|i| ((i * 29 + 5) % vectors_count) as u32)
                            .collect(),
                    ),
                    (
                        "scattered_75_dups",
                        (0..75).map(|i| ((i * 17 + 11) % 50) as u32).collect(),
                    ),
                    (
                        "mixed_runs",
                        (0..20)
                            .chain(100..103)
                            .chain(200..240)
                            .chain([5, 9, 12])
                            .collect(),
                    ),
                ];

                for (name, offsets) in patterns {
                    let mut scores = vec![f32::NAN; offsets.len()];
                    encoded
                        .score_points(&encoded_query, &offsets, &mut scores)
                        .unwrap();
                    for (i, &id) in offsets.iter().enumerate() {
                        assert_eq!(
                            scores[i].to_bits(),
                            expected[id as usize].to_bits(),
                            "distance={distance_type:?} invert={invert} dim={dim} pattern={name} i={i} id={id}"
                        );
                    }
                }
            }
        }
    }
}
