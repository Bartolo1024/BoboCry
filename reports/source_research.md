# Dataset source research

Checked 2026-12-02 using public source pages. Shell DNS was unavailable. Web page access did not provide downloadable files in the workspace. All quoted counts below are **source declarations**, not local verification. Original metadata, actual bytes, labels and checksums remain unverified until acquisition succeeds.

## Donate a Cry

The [official repository README](https://github.com/gveres/donateacry-corpus) describes unchecked contributor uploads. It contains original Android/iOS uploads and a cleaned/updated directory. Labels represent suspected reasons, not independent clinical assessment. Filename codes include hungry, burping, belly pain, discomfort, tired, lonely, cold/hot, scared and unknown. An app UUID identifies an installation, not necessarily one infant. The registry records ODbL database terms and the individual-content DbCL terms. Preserve attribution and review those terms before redistribution. The downloader retrieves the complete default-branch snapshot, including all three directories, and pins its commit. It does not retrieve every historical Git revision. Byte/decoded PCM hashes and installation/recording groups link raw and cleaned versions; edited crops require further review.

## Baby Chillanto

The [INAOE researcher page](https://ccc.inaoep.mx/~kargaxxi/) identifies Carlos Alberto Reyes García and his institutional biosignal research affiliation. A [published study](https://avestia.com/EECSS2023_Proceedings/files/paper/ICBES/ICBES_133.pdf) attributes Baby Chillanto to INAOE and describes normal, hunger, pain, asphyxia and deaf annotations. These are literature descriptions, not confirmation of the contents of a currently obtainable release.

No current unrestricted institutional download or public redistribution license was verified. Contact the researcher/laboratory through the institutional page, state affiliation, research purpose and requested release, and request access, license, permitted processing, metadata dictionary, infant/session grouping and redistribution conditions. Retain the written response privately. No contact was sent. Import an authorized directory/ZIP with `scripts/import_manual.py --dataset chillanto --source PATH --permission-record FILE`.

The supplied [PMC reference](https://pmc.ncbi.nlm.nih.gov/articles/PMC12804663/) presented a browser challenge, and the supplied [IEEE PDF](https://ieeexplore.ieee.org/iel8/6287639/10820123/11132295.pdf) could not be retrieved. Their contents were not used as verified evidence. Medical targets stay outside everyday reason training.

## Kaggle audio and feature tables

Both requested source pages resolved: [Baby Crying Sounds](https://www.kaggle.com/datasets/mennaahmed23/baby-crying-sounds-dataset) and [Donate a Cry features](https://www.kaggle.com/datasets/bhoomikavalani/donateacrycorpusfeaturesdataset). Their pages did not expose readable file metadata. Actual labels, counts, versions and licenses are therefore unknown; none of the proposed silence/laughter/temperature categories is asserted present.

Use the official Kaggle account/API authentication, then rerun the downloader. It saves official metadata, pins the reported version, obtains the entire archive and validates its ZIP CRCs. The feature dataset name suggests derivation from Donate a Cry, but row-level overlap has **not** been established. Conservatively treat them as one leakage family. `prepare_feature_table.py` requires explicit feature/label columns and reviewed per-row recording provenance; no automatic independent train/test split is permitted.

## AxonData

The [official dataset card](https://huggingface.co/datasets/AxonData/infant-cry-detection-dataset) displays 10 train examples while advertising a larger 50+ hour collection. Public card metadata says CC-BY-4.0; the full version is offered commercially through the linked Axonlabs site. The downloader retrieves the full public repository, not the commercial collection, and reports `partially_downloaded` for that scope distinction. Preserve metadata about capture conditions when supplied. This positive-only sample cannot establish a binary detector without separately annotated negatives. No local audio quality/noise measurements are available yet.

## ICSD

The [official README](https://github.com/QingyuLiu0521/ICSD) links [QingyuLiu1/ICSD](https://huggingface.co/datasets/QingyuLiu1/ICSD), where access requires approval. The HF card lists CC-BY-NC-SA-4.0 and additional noncommercial conditions prohibiting sharing without written consent. Source owners retain their rights. Request permission on HF, obtain approval, and provide an official token with dataset read access. The downloader obtains the GitHub snapshot and authorized HF files, including available dataset/material archives.

The README acknowledges Donate a Cry, Chillanto, AudioSet, two snoring datasets, ESC-50, SINS and MUSAN. These are potential overlaps, not independent test data. Provenance is unresolved until actual metadata is inspected. Audio is inventoried but kept out of training until a reviewed annotation/provenance overlay is supplied. The project does not independently mirror every acknowledged upstream corpus or bypass gated source lists.

## CryCeleb2023

The [official card](https://huggingface.co/datasets/Ubenwa/CryCeleb2023) declares approximately 26,000 expiratory cry segments from 786 infants, totaling 6.5 hours. Access requires login and agreement to the provider's conditions. The license is CC-BY-NC-ND-4.0. Use only within permitted research scope; do not redistribute transformed audio. Preserve anonymous infant directories and official train/dev/test partitions. Infant identifiers are used locally only for leakage prevention; no identification is attempted. This is representation/identity research material without everyday reason targets.

## Optional Roboflow images

The requested [crying search](https://universe.roboflow.com/search?q=class%3Acrying) includes unrelated projects, so a crying class alone does not establish infant relevance. Selected candidate: [Babypain baby_pain_classification](https://universe.roboflow.com/babypain/baby_pain_classification), which lists 402 images, three versions, CC-BY-4.0, and crying/not_crying classes. Version 3 is configured for export. The source's name does not authorize pain inference. An apparent [402-image re-export](https://universe.roboflow.com/baby-cry/baby_pain_classification-byrmk) is excluded to avoid likely duplication; exact overlap remains unverified. Export requires official Roboflow access/API credentials. Images remain under their own dataset directory and manifest; no audio reason training consumes them. Image subject identities and original consent provenance remain unverified.
