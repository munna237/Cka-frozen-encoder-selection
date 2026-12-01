"""Create a new VERSION of the published Zenodo record with the current code (revision).

The published record keeps its features and held-out logits; Zenodo carries those
files over to the new version without re-uploading them. This script:

  1. opens a new-version draft of the published record (or reuses an open one);
  2. replaces the code snapshot with a zip of the GitHub repository's current main
     branch, after checking that the zip contains every script the revision relies on;
  3. replaces README.md with the published one, the GitHub URL corrected to
     github.com/munna237/Cka-frozen-encoder-selection and a version note added;
  4. updates the metadata: version, publication date, Tulona's affiliation
     (Independent University, Bangladesh), the GitHub URL, the description;
  5. stops, unless publish=True. Publishing on Zenodo is irreversible: check the
     draft in the browser first.

It prints the concept DOI (always resolves to the latest version) and the new
version's DOI. Cite the concept DOI in the paper so the link never goes stale.

    from zenodo_new_version import new_version
    new_version(token, record_id=24377082, code_zip="/content/code.zip", publish=False)
"""

from __future__ import annotations

import os
import time
import zipfile

GITHUB_URL = "https://github.com/munna237/Cka-frozen-encoder-selection"
OLD_URLS = ("https://github.com/munna237/cka-frozen-encoder-selection",)
CODE_ZIP_NAME = "cka-frozen-encoder-selection-code.zip"
REQUIRED_SCRIPTS = ("verify_v3.py", "oracle_bound_audit.py", "make_table_s16.py", "class_conditional_convergence.py",
                    "class_conditional_cap_check.py", "secondary_and_weighting.py", "unmatched_pairs.py",
                    "reviewer.py", "reviewer2.py")
AFFILIATIONS = {"Tulona, Reefka Fabliha": "Independent University, Bangladesh"}
VERSION_NOTE = ("Version {version} ({date}): the code snapshot is updated to the revised manuscript. It adds the "
                "review-response analyses (code/oracle_bound_audit.py, code/make_table_s16.py, "
                "code/class_conditional_convergence.py, code/class_conditional_cap_check.py, "
                "code/secondary_and_weighting.py, code/unmatched_pairs.py) and their outputs in results/reviewer/. "
                "Version 1.2 adds requirements-lock.txt (the pinned environment), the revision section of docs/REPRODUCE.md, "
                "Supplementary Table S17 and one rounding rule (half up) for every printed rate. Version 1.3 adds the "
                "iteration-limit check of the six pathology pools (results/reviewer/class_conditional_cap_check.json). "
                "The features and held-out logits are unchanged from version 1.0.")


def check_code_zip(path):
    """The snapshot must contain every script the revised paper cites."""
    with zipfile.ZipFile(path) as z:
        names = {os.path.basename(n) for n in z.namelist() if "/code/" in n}
    missing = [s for s in REQUIRED_SCRIPTS if s not in names]
    with zipfile.ZipFile(path) as z:
        top = {n.split("/", 1)[1]: n for n in z.namelist() if "/" in n}
        if "requirements-lock.txt" not in top:
            missing.append("requirements-lock.txt")
        if "docs/REPRODUCE.md" not in top or b"## 1b. Revision analyses" not in z.read(top["docs/REPRODUCE.md"]):
            missing.append("docs/REPRODUCE.md section 1b")
        cap = "results/reviewer/class_conditional_cap_check.json"
        if cap not in top or b'"stopped_at_limit"' not in z.read(top[cap]) or b'"skipped"' in z.read(top[cap]):
            missing.append(cap + " with the pathology rows")
        if "results/reviewer/table_S17_oracle_counts.tex" not in top:
            missing.append("results/reviewer/table_S17_oracle_counts.tex")
    if missing:
        raise RuntimeError(f"code snapshot lacks {missing}: download it again after the latest push")
    return sorted(names)


def fix_text(text):
    for u in OLD_URLS:
        text = text.replace(u, GITHUB_URL)
    return text


def revised_metadata(md, version, date):
    md = {k: v for k, v in md.items() if k not in ("doi", "conceptdoi")}
    md["version"] = version
    md["publication_date"] = date
    md["creators"] = [dict(c, affiliation=AFFILIATIONS.get(c.get("name"), c.get("affiliation"))) for c in md["creators"]]
    md["related_identifiers"] = [dict(r, identifier=fix_text(r["identifier"])) for r in md.get("related_identifiers", [])]
    if not any(r["identifier"] == GITHUB_URL for r in md["related_identifiers"]):
        md["related_identifiers"].append({"identifier": GITHUB_URL, "relation": "isSupplementTo", "resource_type": "software"})
    note = VERSION_NOTE.format(version=version, date=date)
    desc = fix_text(md.get("description", ""))
    if note not in desc:
        desc = f"<p>{note}</p>" + desc
    md["description"] = desc
    md["prereserve_doi"] = True
    return md


def _open_new_version(zc, record_id):
    """Return the new-version draft of record_id, reusing one that is already open."""
    r = zc.s.post(f"{zc.base}/deposit/depositions/{record_id}/actions/newversion")
    if r.status_code < 400:
        j = r.json()
        latest = (j.get("links") or {}).get("latest_draft")
        return zc.s.get(latest).json() if latest else j
    # an open draft of a new version already exists: find it
    for d in zc.open_drafts():
        full = zc.get(d["id"])
        if str(full.get("conceptrecid")) == str(zc.get(record_id).get("conceptrecid")):
            return full
    raise RuntimeError(f"could not open a new version of {record_id} ({r.status_code}): {r.text[:400]}")


def _delete_file(zc, dep, filename):
    for f in dep.get("files", []):
        if f["filename"] == filename:
            r = zc.s.delete(f"{zc.base}/deposit/depositions/{dep['id']}/files/{f['id']}")
            if r.status_code >= 400:
                raise RuntimeError(f"could not remove {filename} ({r.status_code}): {r.text[:300]}")


def _download(zc, dep, filename):
    for f in dep.get("files", []):
        if f["filename"] == filename:
            r = zc.s.get(f["links"]["download"])
            r.raise_for_status()
            return r.content
    return None


def new_version(token, record_id, code_zip, version="1.1", publish=False, sandbox=False, workdir="/content", verbose=True,
                session=None):
    from export_zenodo import Zenodo
    names = check_code_zip(code_zip)
    if verbose:
        print(f"code snapshot OK: {len(names)} files under code/, all {len(REQUIRED_SCRIPTS)} required scripts present")
    zc = Zenodo(token, sandbox=sandbox, session=session)
    pub = zc.get(record_id)
    if not pub.get("submitted"):
        raise RuntimeError(f"{record_id} is not a published record")
    dep = _open_new_version(zc, record_id)
    if verbose:
        print(f"new-version draft {dep['id']}: {zc.web}/deposit/{dep['id']}")

    # README: the published one, URL corrected and the version note added
    date = time.strftime("%Y-%m-%d")
    readme = _download(zc, dep, "README.md") or _download(zc, pub, "README.md")
    if readme is not None:
        text = fix_text(readme.decode("utf-8"))
        note = VERSION_NOTE.format(version=version, date=date)
        if note not in text:
            if "## Version history" in text:
                text = text.rstrip("\n") + "\n\n" + note + "\n"
            else:
                text = text.rstrip("\n") + "\n\n## Version history\n\n" + note + "\n"
        rp = os.path.join(workdir, "README.md")
        with open(rp, "w", encoding="utf-8") as fh:
            fh.write(text)
        _delete_file(zc, dep, "README.md")
        dep = zc.get(dep["id"])
        zc.upload(dep, rp, verbose=verbose)

    # code snapshot
    target = os.path.join(workdir, CODE_ZIP_NAME)
    if os.path.abspath(code_zip) != os.path.abspath(target):
        import shutil
        shutil.copyfile(code_zip, target)
    _delete_file(zc, dep, CODE_ZIP_NAME)
    dep = zc.get(dep["id"])
    zc.upload(dep, target, verbose=verbose)

    dep = zc.set_metadata(dep["id"], revised_metadata(pub["metadata"], version, date))
    doi = ((dep.get("metadata") or {}).get("prereserve_doi") or {}).get("doi")
    concept = pub.get("conceptdoi") or f"10.5281/zenodo.{pub.get('conceptrecid')}"
    files = sorted(f["filename"] for f in zc.get(dep["id"]).get("files", []))
    if verbose:
        print(f"\nfiles in the new version ({len(files)}):", ", ".join(files))
        print(f"version it was made from: {pub.get('doi')}")
        print(f"new version DOI         : {doi}")
        print(f"concept DOI (all versions, always the latest): {concept}")
    if publish:
        r = zc.s.post(f"{zc.base}/deposit/depositions/{dep['id']}/actions/publish")
        if r.status_code >= 400:
            raise RuntimeError(f"publish failed ({r.status_code}): {r.text[:400]}")
        if verbose:
            print("PUBLISHED:", r.json().get("doi"))
    elif verbose:
        print("\nNot published. Open the draft link above, check files and metadata, then press Publish.")
    return {"draft_id": dep["id"], "doi": doi, "concept_doi": concept, "version1_doi": pub.get("doi"), "files": files}
