# Release and compatibility policy

The first stable tag is `v1.0.0`. A candidate is not released until its immutable tag has been published. The [changelog](../CHANGELOG.md), [migration guide](MIGRATION_V1.md), source, tests and owning package contracts must describe the same revision.

## Compatibility from v1

Use semantic versioning. Preserve supported public import paths, exported API signatures, documented sentinel identity, ownership, deterministic ordering, input domains and published numerical/state contracts in compatible releases. Patch releases fix defects within the contract; minor releases may add backward-compatible functionality. Document bug fixes that necessarily change previously incorrect outputs. Changes to numerical rounding, tie-breaking, validation precedence, error class or checkpoint interoperability require an explicit contract review, not just an implementation review.

A versioned snapshot or model format has its own compatibility and integrity policy; do not promise arbitrary state migration or authentication. Experimental model and research-only packages retain their published restrictions. Those labels do not authorize silent breaking API changes within v1. A breaking public change requires a major version decision. No module suffix is added at v1; v2 and later use Go's semantic import versioning.

## Prepare an exact release candidate

1. Use a clean checkout of `main` and record `git rev-parse HEAD`. Check `git status --short`, `git tag --list`, the declared Go version and all package paths. Do not retag a published version.
2. Verify the module has no unintended third-party requirements. Run `go list ./...`, `go mod verify` and `go mod tidy`; a clean candidate must not acquire an unexplained diff. Run the [local contributor checks](../CONTRIBUTING.md#5-local-verification-commands).
3. On that exact commit, run the `CI` workflow manually, before tagging. Ordinary PR checks and tag checks alone do not establish pre-publication release evidence. The manual run includes vet, race tests and repeated composite stdout verification.
4. Review a fresh statement coverage profile against the [UES](lvlath_UES.md). Codecov status is informational; a green status does not prove the package/file coverage requirement. Review each package and instrumented production file, including non-rounded threshold comparisons. Record any outstanding gap; a release waiver, if the maintainer explicitly approves one, must identify its scope and rationale. Do not round away a failure or silently lower the threshold.
5. Use a fresh downstream module with no hidden replace or legacy imports to verify the candidate's public imports; before publication use an exact commit, after publication repeat with the tag. Verify case-sensitive documentation paths, examples, versioned artifacts, error semantics and representative benchmarks under the declared toolchain.
6. Confirm the changelog, migration guide and release notes state the actual implemented scope. Do not claim unavailable performance, full research admission, or passing tests without evidence.

From the repository root, reproduce the essential checks with:

```sh
go version
go list ./...
go mod verify
go vet ./...
go test -count=1 -covermode=atomic -coverprofile=coverage.out ./...
go tool cover -func=coverage.out
go test -race -count=1 ./...
CGO_ENABLED=0 go test -count=1 ./...
golangci-lint --version
golangci-lint run
go run ./examples/verify.go -repeat
go run ./examples/verify.go -race
```

Use golangci-lint v1.64.8 with the current v1-format `.golangci.yml`. The linter is a development tool, not a module dependency. A later v2 migration must change the tool and its configuration together. The `go tool cover -func` total alone is not the UES file/package coverage gate; inspect the profile at the appropriate aggregation levels.

## Publish only the verified revision

These commands are maintainer actions, not an automatic CI publishing job. After the checks pass, review the exact commit and confirm `v1.0.0` does not already exist locally or remotely:

```sh
git fetch origin --tags
git switch main
git pull --ff-only
git status --short
git rev-parse HEAD
git tag -a v1.0.0 -m "lvlath v1.0.0: first stable release" <verified-commit-sha>
git push origin refs/tags/v1.0.0
```

Do not substitute a newly changed HEAD for the verified SHA. The tag push runs CI again; publish the GitHub Release against that tag with the v1 changelog and migration link. For a signing policy, use the maintainer's configured signed-tag process instead of an unsigned annotated tag.

In a clean consumer module, verify public download and reference resolution:

```sh
go mod download -json github.com/lvlath/go@v1.0.0
go list -m -json github.com/lvlath/go@v1.0.0
```

Check the selected-version GoDoc and repeat representative downstream tests against the tagged module. If a released defect is found, keep the immutable tag and prepare a corrective version with a documented scope. Do not force-push a release tag or conceal the failure.
