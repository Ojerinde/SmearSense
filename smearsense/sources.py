"""Registry of public thick-smear datasets: where each file lives, its publisher
checksum, its licence and the role it plays in validation.

Every URL points at the original publisher (Harvard Dataverse, Zenodo, NLM,
Mendeley Data, UCL figshare), never at a third-party mirror, so that each
download can be checked against the checksum the publisher states. Checksums and
sizes were read from the publishers' APIs on 5 December 2026.

Roles
-----
``loso``  Sources with box labels for parasites and white blood cells. They take
          turns as the unseen site in leave-one-source-out validation.
``test``  Sources used only for testing, never for training or model choice. The
          two Nigerian sources are here so that the first Nigerian result is a
          true hold-out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/{}"
ZENODO = "https://zenodo.org/api/records/{rec}/files/{key}/content"


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    size: Optional[int] = None
    md5: Optional[str] = None
    sha256: Optional[str] = None
    git_sha1: Optional[str] = None  # Hugging Face files kept in git (not LFS) carry this hash
    auth: Optional[str] = None  # "hf": needs a Hugging Face token with access to a gated dataset
    optional: bool = False  # documentation only: a failed fetch is recorded in the build report, not fatal


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    country: str
    capture: str
    labels: str  # boxes, image, slide
    role: str  # loso, test
    licence: str
    commercial_use: bool
    citation: str
    landing: str
    files: tuple[RemoteFile, ...] = field(default_factory=tuple)
    notes: str = ""


SOURCES: dict[str, Source] = {}


def _add(s: Source) -> None:
    SOURCES[s.key] = s


_add(Source(
    key="nlm_bangladesh",
    title="NLM thick smears, P. falciparum (150 patients) and uninfected (50 patients)",
    country="Bangladesh (Chittagong Medical College Hospital)",
    capture="Smartphone camera at the microscope eyepiece, 3024 x 4032 JPEG",
    labels="boxes", role="loso",
    licence="Released by the US National Library of Medicine for research; no licence named on the data page",
    commercial_use=False,
    citation=("Yang F, Poostchi M, Yu H, et al. Deep learning for smartphone-based malaria parasite "
              "detection in thick blood smears. IEEE J Biomed Health Inform. 2020;24(5):1427-1438. "
              "doi:10.1109/JBHI.2019.2939121"),
    landing="https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html",
    files=(
        RemoteFile("ThickBloodSmears_150.zip",
                   "https://data.lhncbc.nlm.nih.gov/public/Malaria/Thick_Smears_150/ThickBloodSmears_150.zip",
                   size=3923792228,
                   sha256="520d1e5360ea78518af5f089bb1f962b5e903a962b040f51ffae6e02a4ebcfe5"),
        RemoteFile("NIH-NLM-ThickBloodSmearsU.zip",
                   "https://data.lhncbc.nlm.nih.gov/public/Malaria/NIH-NLM-ThickBloodSmearsU/NIH-NLM-ThickBloodSmearsU.zip",
                   size=2452470961,
                   sha256="9a6c3dbd6da524e1d99a0429e1d7eff8b24c877e5cc6e35b99941104918a4abf"),
    ),
    notes=("NLM publishes no checksum; the SHA-256 values here were recorded from the first "
           "download (5 December 2026) and every later build must match them. Treated as "
           "non-commercial until NLM confirms the terms in writing."),
))

_add(Source(
    key="lacuna_uganda",
    title="Lacuna Malaria Datasets, Uganda thick smears (Makerere AI Health Lab release with labels)",
    country="Uganda (Kiruddu National Referral Hospital, Mulago Hospital)",
    capture="Smartphone in a 3D-printed eyepiece adapter; phone model recorded per image",
    labels="boxes", role="loso",
    licence="CC0 1.0 (Hugging Face dataset card); CC BY 4.0 on the Dataverse record of the same images",
    commercial_use=True,
    citation=("Nakasi R, et al. A dataset of blood slide images for AI-based diagnosis of malaria. "
              "Data in Brief. 2025;58:111190. doi:10.1016/j.dib.2024.111190. Labelled release: "
              "huggingface.co/datasets/MakAIHealthLab/malaria-datasets"),
    landing="https://huggingface.co/datasets/MakAIHealthLab/malaria-datasets",
    notes=("The Dataverse record (doi:10.7910/DVN/VEADSE, version 3) holds the 2,942 thick images "
           "and a phone and slide spreadsheet, but its labels-yolo folders are empty. The labelled "
           "split (lacuna-thick train/dev/test) is on the lab's gated Hugging Face dataset; access "
           "is granted by the lab on request. Files and hashes are listed from the Hugging Face API "
           "at build time. Its label format is read once access is granted, before a converter is written."),
))

_add(Source(
    key="lacuna_ghana",
    title="Lacuna Malaria Datasets, Ghana thick smears (minoHealth AI Labs)",
    country="Ghana (Princess Marie Louise Children's Hospital, Accra)",
    capture="Phone camera at the microscope",
    labels="boxes", role="loso",
    licence="CC BY 4.0 (Harvard Dataverse record)", commercial_use=True,
    citation=("minoHealth AI Labs and Makerere AI Lab. Lacuna Malaria Datasets. Harvard Dataverse, "
              "version 5, 2024. doi:10.7910/DVN/VEADSE"),
    landing="https://doi.org/10.7910/DVN/VEADSE",
    files=(
        RemoteFile("Thick_Ghana.part1.rar", DATAVERSE.format(10428487), 2147483648,
                   md5="3909f1dfc9376877cf0ff6798b79554b"),
        RemoteFile("Thick_Ghana.part2.rar", DATAVERSE.format(10428486), 2147483648,
                   md5="670d82a402d06c027c31001a8d0ee549"),
        RemoteFile("Thick_Ghana.part3.rar", DATAVERSE.format(10428485), 695375448,
                   md5="2159053940fc0db1c63ac8d2051e91a6"),
        RemoteFile("DATASHEET_FOR_MALARIA_DATASETS-GHANA.pdf", DATAVERSE.format(7225282), 126417,
                   md5="3e7a13282d8c8404f7d960ad5c5eceb1"),
    ),
))

_add(Source(
    key="shaka_tanzania",
    title="Malaria blood smear image dataset (University of Dodoma, Benjamin Mkapa Hospital)",
    country="Tanzania (Dodoma)",
    capture="iPhone 6s mounted on an Olympus microscope; images cut into 750 x 750 tiles",
    labels="boxes", role="loso",
    licence="CC BY 4.0", commercial_use=True,
    citation=("Shaka M, Apina FR, Waigama N, et al. Malaria Blood Smear Image Dataset Creation. "
              "Zenodo. 2020. doi:10.5281/zenodo.4314960"),
    landing="https://doi.org/10.5281/zenodo.4314960",
    files=(
        RemoteFile("malaria_dataset.zip", ZENODO.format(rec=4314960, key="malaria_dataset.zip"), 148929925,
                   md5="785f978f766047a7717ebb8dcaeedcdf"),
    ),
    notes=("40 patients (20 positive), labelled by three laboratory technologists. No patient ID is "
           "published; mapper.csv links each tile to its original photograph, which is the "
           "grouping unit."),
))

_add(Source(
    key="colombia_ins",
    title="Romanowsky-stained thick blood smear images (Instituto Nacional de Salud, Colombia)",
    country="Colombia",
    capture="Zeiss Axio Scope A1 microscope camera, 100x objective, 2452 x 2056 PNG",
    labels="boxes", role="loso",
    licence="CC BY 4.0", commercial_use=True,
    citation=("Martinez C, Suarez DR, Fong W, et al. Malaria parasite of Romanowsky-stained thick blood "
              "smears. Zenodo. 2022. doi:10.5281/zenodo.7484518. Method paper: Sensors. "
              "2025;25(2):390. doi:10.3390/s25020390"),
    landing="https://doi.org/10.5281/zenodo.7484518",
    files=(
        RemoteFile("data_base_malaria.csv", ZENODO.format(rec=7484518, key="data_base_malaria.csv"),
                   md5="f9bbd8d144201c05f91e1c44e5097c01"),
        RemoteFile("Database.pdf", ZENODO.format(rec=7484518, key="Database.pdf"),
                   md5="cb1e1fb5e708e6c0717a710365a87481", optional=True),
        # The 1,000 PNG images are listed from the Zenodo API at build time, each with its MD5.
    ),
    notes=("100 slides, 10 fields each; slide ID is the file-name prefix (c54_5 is slide c54). "
           "Labelled in Labelbox by staff certified in malaria parasite stage identification. "
           "Different continent, microscope camera and species mix: the hardest unseen site."),
))

_add(Source(
    key="bowen_nigeria",
    title="Blood smear images for AI-based malaria parasite prediction (Bowen University)",
    country="Nigeria (Iwo, Port Harcourt and WHO reference slides, per file-name prefixes)",
    capture="Not stated in the record",
    labels="image", role="test",
    licence="CC BY 4.0", commercial_use=True,
    citation=("Adebayo S, Adeleke O, et al. Blood smear images dataset for AI-based malaria parasite "
              "prediction. Mendeley Data. 2024. doi:10.17632/6zpxnhjxzz.1"),
    landing="https://doi.org/10.17632/6zpxnhjxzz.1",
    notes=("833 raw images in positive and negative folders, scored per image. The 250 annotated "
           "images are not a detection reference (undocumented classes, region boxes, a thin smear) "
           "and mostly duplicate raw images. Smear type is marked by a person in bowen_review.csv. "
           "Files are listed from the Mendeley API at build time, each with its SHA-256. The meaning "
           "of the PH and WHO prefixes must be confirmed with the authors."),
))

_add(Source(
    key="nmaist_tanzania",
    title="Blood smear imagery dataset for malaria parasite detection (NM-AIST)",
    country="Tanzania (five health centres, Tanga region)",
    capture="4K SONY IMX334 camera on a compound microscope, 100x oil, 3840 x 2160 JPEG",
    labels="image", role="test",
    licence="CC0 1.0", commercial_use=True,
    citation=("Lufyagila B, Mgawe B, Sam A. Blood smear imagery dataset for malaria parasite detection: "
              "a case of Tanzania. Data in Brief. 2024;57:111169. doi:10.1016/j.dib.2024.111169. "
              "Data: doi:10.7910/DVN/O2WVWA"),
    landing="https://doi.org/10.7910/DVN/O2WVWA",
    files=(
        RemoteFile("Thick_Infected.zip", DATAVERSE.format(10577427), 835517428,
                   md5="1933f36c8b5c79a51dd006fd36cac3a9"),
        RemoteFile("Thick_Uninfected.zip", DATAVERSE.format(10577428), 972509797,
                   md5="484e06f70d2dff24d9671020bbbf3018"),
    ),
    notes="Image-level labels only, 75 patients; no patient ID per image, so results are per image.",
))

_add(Source(
    key="ucl_ibadan",
    title="Giemsa-stained thick blood films (FASt-Mal, University College Hospital Ibadan)",
    country="Nigeria (Ibadan)",
    capture="Microscope camera, 100x oil objective, 100 fields per sample",
    labels="slide", role="test",
    licence="CC BY-NC-SA 4.0", commercial_use=False,
    citation=("Manescu P, Shaw MJ, Elmi M, et al. Expert-level automated malaria diagnosis on routine "
              "blood films with deep neural networks. Am J Hematol. 2020;95:883-891. "
              "doi:10.1002/ajh.25827. Data: UCL Research Data Repository, doi:10.5522/04/12173568"),
    landing="https://doi.org/10.5522/04/12173568",
    files=(
        RemoteFile("FASTMAL_THICK_FILMS.zip", "https://ndownloader.figshare.com/files/22404945", 2698952967,
                   md5="5030eac34faaec9f70e184112ab920f4"),
        RemoteFile("tbf_samples_parasite_count.csv", "https://ndownloader.figshare.com/files/22404948", 5154,
                   md5="5f0f6c883bbe098254639e5d87b6f25e"),
    ),
    notes=("Non-commercial licence: built only when allow_noncommercial is set, for research testing, "
           "never for training a product model."),
))


def get(key: str) -> Source:
    try:
        return SOURCES[key]
    except KeyError:
        raise KeyError(f"unknown source {key!r}; known: {', '.join(SOURCES)}") from None


def loso_keys() -> list[str]:
    return [k for k, s in SOURCES.items() if s.role == "loso"]


def test_keys(allow_noncommercial: bool = False) -> list[str]:
    return [k for k, s in SOURCES.items()
            if s.role == "test" and (s.commercial_use or allow_noncommercial)]
