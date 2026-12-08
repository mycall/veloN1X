#[path = "../../src/bf12.rs"]
mod bf12;

#[test]
fn plane_split_matches_scalar_at_vector_boundaries() {
    // One byte of padding exercises the byte-slice API on a non-u16-aligned address.
    for n in [0, 1, 15, 16, 17, 31, 32, 33] {
        let mut storage = vec![0xa5; 1 + 2 * n];
        let input = &mut storage[1..];
        let mut expected_sign_mantissa = Vec::new();
        let mut expected_exponent = Vec::new();
        for (i, pair) in input.chunks_exact_mut(2).enumerate() {
            let word = (i as u16).wrapping_mul(0x9e37).wrapping_add(0x8081);
            pair.copy_from_slice(&word.to_le_bytes());
            expected_sign_mantissa.push(((word & 0x7f) << 1 | word >> 15) as u8);
            expected_exponent.push((word >> 7) as u8);
        }
        let mut sign_mantissa = vec![0; n];
        let mut exponent = vec![0; n];
        bf12::split_bf16_planes(input, &mut sign_mantissa, &mut exponent);
        assert_eq!(sign_mantissa, expected_sign_mantissa);
        assert_eq!(exponent, expected_exponent);

        let mut output = vec![0xcc; 2 * n + 2];
        bf12::merge_bf16_planes(&sign_mantissa, &exponent, &mut output[1..1 + 2 * n]);
        assert_eq!(&output[1..1 + 2 * n], input);
        assert_eq!(output[0], 0xcc);
        assert_eq!(output[1 + 2 * n], 0xcc);
    }
}
