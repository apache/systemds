# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Read and follow `AGENTS.md` and `CONTRIBUTING.md`. Key points: agents must never open PRs/issues,
post comments, or push; remind the contributor that AI use must be disclosed with an
`Assisted-by: AI` line in commit message and PR. Commit titles use tags `[SYSTEMDS-<jira#>]`,
`[MINOR]`, `[DOC]`, `[HOTFIX]`; history is linear (rebase, never force-push).

## Build and test

Java 17, Maven.

```bash
mvn package -DskipTests                 # build target/SystemDS.jar
mvn clean package -P distribution       # full distribution (needed before Python tests)
mvn test-compile                        # compile main + tests

# Tests: the `test` property selects classes (default in pom: org.apache.sysds.test.usertest.**)
mvn test -Dtest=BuiltinKmeansTest
mvn test -Dtest="BuiltinKmeansTest#testKMeansDenseBinSingleRewritesCP"
mvn test -Dtest="**.functions.builtin.part1.**"
# Federated tests must run single-threaded:
mvn test -Dtest="**.functions.federated.primitives.part1.**" -Dtest-threadCount=1 -Dtest-forkCount=1
```

CI (`.github/workflows/javaTests.yml`) runs tests in a Docker image (`apache/systemds:testing-latest`,
see `docker/`) partitioned by package pattern; that matrix shows how suites are grouped. Some tests
need R (`src/test/scripts/installDependencies.R`) for reference results.

Run DML scripts: `bin/systemds script.dml -nvargs X=in.csv` (see `docs/site/run.md`).

Python API (`src/main/python`, requires built jar):
```bash
cd src/main/python && python create_python_dist.py
python -m unittest discover -s tests -p 'test_*.py'      # or: unittest-parallel -t . -s tests
python -m unittest tests/matrix/test_xxx.py              # single file
```
Federated Python tests: `tests/federated/runFedTest.sh`. Scuro (multimodal) tests: `tests/scuro`.

Formatting: Eclipse profile `dev/CodeStyle_eclipse.xml` (tabs). Do not run `mvn formatter:format`
on the whole tree; `dev/format-changed.sh --force` formats only edited lines and needs careful review.
New files need the Apache license header.

## Architecture

SystemDS compiles DML (R-like) scripts into hybrid execution plans. Compilation chain, all under
`src/main/java/org/apache/sysds/`:

1. `api/DMLScript` — CLI entry; `api/mlcontext`, `api/jmlc`, `api/PythonDMLScript` — embedded APIs
   (Spark MLContext, low-latency scoring, Py4J gateway for the Python package).
2. `parser/` — DML parsing (ANTLR), statement blocks, validation, IPA input.
3. `hops/` — high-level operator DAGs; `hops/rewrite` (algebraic rewrites), `hops/ipa`
   (inter-procedural analysis), `hops/recompile` (dynamic recompilation with runtime sizes),
   `hops/codegen` (operator fusion), `hops/cost`, `hops/fedplanner`. `OptimizerUtils` holds
   global optimizer flags (tests toggle them, e.g. `ALLOW_ALGEBRAIC_SIMPLIFICATION`).
   Exec-type choice (CP vs SPARK vs FED vs GPU vs OOC) is made per hop from memory estimates.
4. `lops/` — low-level operators, generate instruction strings.
5. `runtime/` — `controlprogram/` (program blocks, parfor, paramserv, federated workers/coordinator,
   buffer pool in `caching/`), `instructions/{cp,spark,fed,gpu,ooc,cpfile}` with matching
   `*InstructionParser`, `matrix/data/` (`MatrixBlock`, `LibMatrix*` kernels), `frame/data/`
   (`FrameBlock`), `compress/` (compressed linear algebra), `lineage/` (tracing + reuse cache),
   `transform/` (encoders), `io/` readers/writers.
6. `common/` — `Builtins` enum (registry of builtin functions), `Opcodes`, `Types`.

Builtin functions: many are DML scripts in `scripts/builtin/<name>.dml`, registered in
`common/Builtins.java` (`true` flag = script-based). `scripts/nn` is the DML neural-net library;
`scripts/staging` holds experimental algorithms. Config defaults: `conf/SystemDS-config-defaults.xml`.

## Test conventions

Java tests: `src/test/java/org/apache/sysds/test/` — `component/` (plain JUnit unit tests of Java
classes) and `functions/` (end-to-end DML tests). Function tests extend `AutomatedTestBase`:
`addTestConfiguration` in `setUp`, `loadTestConfiguration`, set `fullDMLScriptName` to
`SCRIPT_DIR + TEST_DIR + name + ".dml"` (scripts in `src/test/scripts/functions/...`), set
`programArgs`, write inputs via `writeInputMatrixWithMTD`, call `runTest(...)`, optionally
`runRScript` and compare with `TestUtils`. Use `setExecMode(ExecType)` and restore global flags in
`finally`.
