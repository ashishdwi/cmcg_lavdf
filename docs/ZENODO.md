# Getting the repository DOI (needed for the paper's availability statement)
1. Create the GitHub repo (public) and push this folder.
2. Sign in at https://zenodo.org with GitHub -> Account -> GitHub -> toggle ON this repository.
3. On GitHub: Releases -> "Draft a new release" -> tag `v1.0.0` -> Publish. Zenodo archives it automatically.
4. Open the Zenodo record, copy the DOI (the "all versions" concept DOI or the version DOI).
5. Put the DOI in `CITATION.cff`, in `README.md`, and in the paper (Section "Data and code availability").
6. Reviewers often want access before acceptance: use the Zenodo record's DOI now and state the repo is public (not "on acceptance").
