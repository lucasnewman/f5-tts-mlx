import pytest
from f5_tts_mlx.generate import generate


def test_generate_missing_ref_audio_text():
    """
    Test that providing a custom ref_audio_path without ref_audio_text
    raises a ValueError to prevent downstream concatenation errors.
    """
    test_audio_path = "f5_tts_mlx/tests/test_en_1_ref_short.wav"

    expected_error_msg = "ref_audio_text must be provided when using a custom ref_audio_path"

    with pytest.raises(ValueError, match=expected_error_msg):
        generate(
            generation_text="This should fail before generation begins.",
            ref_audio_path=test_audio_path,
            ref_audio_text=None  # Explicitly omitted
        )


def test_generate_with_valid_ref_audio():
    """
    Test that providing both the ref_audio_path and ref_audio_text passes the validation step.
    """
    test_audio_path = "f5_tts_mlx/tests/test_en_1_ref_short.wav"
    test_ref_text = "Some call me nature, others call me mother nature."

    try:
        # We only pass estimate_duration=True and steps=1 to make it fail fast or exit
        # quickly if it actually attempts to run the model during the test suite.
        generate(
            generation_text="Testing valid input",
            ref_audio_path=test_audio_path,
            ref_audio_text=test_ref_text,
            steps=1
        )
    except ValueError as e:
        if "ref_audio_text must be provided" in str(e):
            pytest.fail("ValueError was incorrectly raised when both path and text were provided.")