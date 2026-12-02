from unittest import mock

from huggingface_hub.utils import filter_repo_objects

from DashAI.back.dependencies.downloads import downloadable
from DashAI.back.dependencies.downloads.downloadable import HFDownloadableMixin

from dashai_stable_diffusion_controlnet_canny_model import (
    stable_diffusion_controlnet_canny_model as canny,
)

Model = canny.StableDiffusionControlNetCannyModel
PIPELINE_REPO = "stabilityai/stable-diffusion-3.5-large"
CONTROLNET_REPO = "stabilityai/stable-diffusion-3.5-large-controlnet-canny"
EXTRA_PATTERNS = [
    "sd3.5_large.safetensors",
    "text_encoders/*",
    "*.fp16*",
    "*.png",
    "*.jpg",
    "*example_workflow.json",
]
KEPT = [
    "model_index.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "text_encoder_3/model-00001-of-00002.safetensors",
    "text_encoder_3/model.safetensors.index.json",
    "text_encoder/model.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
    "config.json",
    "diffusion_pytorch_model.safetensors",
]
DROPPED = [
    "sd3.5_large.safetensors",
    "text_encoders/t5xxl_fp16.safetensors",
    "text_encoder_3/model.fp16-00001-of-00002.safetensors",
    "text_encoder_3/model.safetensors.index.fp16.json",
    "text_encoder/model.fp16.safetensors",
    "sample_result.png",
    "SD3.5L_example_workflow.json",
]


def _make_repo_dir(root, repo_id):
    target = root / "StableDiffusionControlNetCannyModel" / repo_id.split("/")[-1]
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}")
    return target


def test_variant_declares_a_download():
    assert issubclass(Model, HFDownloadableMixin)
    assert Model.REQUIRES_DOWNLOAD is True
    assert Model.hf_repos() == [(PIPELINE_REPO, "model"), (CONTROLNET_REPO, "model")]
    assert Model.DOWNLOAD_SIZE_BYTES == 36242444961


def test_base_declares_no_repos():
    assert canny.StableDiffusion35ControlNetGenerationModel.hf_repos() == []


def test_metadata_flags_the_download():
    metadata = Model.get_metadata()

    assert metadata["requires_download"] is True
    assert metadata["download_size_bytes"] == 36242444961


def test_component_dir_lives_under_the_components_root(components_root):
    assert Model.component_dir() == components_root / Model.__name__


def test_is_downloaded_needs_both_repos(components_root):
    assert Model.is_downloaded() is False

    _make_repo_dir(components_root, PIPELINE_REPO)
    assert Model.is_downloaded() is False

    _make_repo_dir(components_root, CONTROLNET_REPO)
    assert Model.is_downloaded() is True


def test_ignore_patterns_extend_the_defaults():
    patterns = Model.HF_IGNORE_PATTERNS

    assert patterns[: len(HFDownloadableMixin.HF_IGNORE_PATTERNS)] == list(
        HFDownloadableMixin.HF_IGNORE_PATTERNS
    )
    assert patterns[len(HFDownloadableMixin.HF_IGNORE_PATTERNS) :] == EXTRA_PATTERNS


def test_ignore_patterns_keep_only_what_the_pipeline_loads():
    kept = list(
        filter_repo_objects(KEPT + DROPPED, ignore_patterns=Model.HF_IGNORE_PATTERNS)
    )

    assert kept == KEPT


def test_download_applies_the_credential_before_fetching(
    components_root, fake_credentials
):
    def fetch(**kwargs):
        fake_credentials.append(kwargs["repo_id"])

    with mock.patch.object(
        downloadable, "snapshot_download", side_effect=fetch
    ) as snapshot:
        Model.download()

    assert fake_credentials == [
        "HuggingFaceCredential",
        PIPELINE_REPO,
        CONTROLNET_REPO,
    ]
    local_dirs = [call.kwargs["local_dir"] for call in snapshot.call_args_list]
    assert local_dirs == [
        str(components_root / Model.__name__ / "stable-diffusion-3.5-large"),
        str(
            components_root
            / Model.__name__
            / "stable-diffusion-3.5-large-controlnet-canny"
        ),
    ]
    for call in snapshot.call_args_list:
        assert call.kwargs["repo_type"] == "model"
        for pattern in EXTRA_PATTERNS:
            assert pattern in call.kwargs["ignore_patterns"]
