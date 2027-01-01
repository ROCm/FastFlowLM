#!/usr/bin/env python3
"""Decides, from the files a pull request or push changes, what CI must test.

    changes.py --base <sha> --head <sha> [--github-output]
    changes.py --files src/server/server.cpp docs/index.md

Outputs (printed, and appended to $GITHUB_OUTPUT with --github-output):
  run_tests  false only when every changed file is documentation, otherwise
             never built or packaged, or used by no Build and Test job
             (OUTSIDE_BUILD_AND_TEST: workflows, actions and script/ci files
             outside build_and_test_closure, scan configs, the CI unit tests, the src/test programs cpu-tests.yml runs or no CI
             builds, developer scripts), or a src/model_info.json change to
             records no catalog entry downloads (inert_model_info), so no
             NPU runner is reserved for it.
             A package or installer input no test observes (BUILD_ONLY)
             builds the packages with suites "none" and no HIPEP
  families   comma-separated model families (details.family in
             src/model_list.json) the pr tier tests every model of, instead
             of one per engine. On a pull request or a merge queue entry:
             those whose NPU catalog entries the change adds, removes or
             edits (a new model's among them), those a changed test's suite
             needs (SUITE_FAMILIES), and a draft family whose frontend serves
             two kinds of drafter (TWO_DRAFTER_FAMILIES) when code or kernels
             reach it. A family it reaches only through code every model of
             the family runs is in one_model_families instead, and the
             models its changed kernels run on are in kernel_models. Every
             other event names all of those families here, so a push to
             main, the nightly or a dispatch tests each of their models
  one_model_families
             comma-separated families a pull request or a merge queue entry
             reaches only through code every model of theirs runs: their
             frontend (FRONTEND: src/{common,include}/AutoModel/modeling_*),
             their engine (its headers, prebuilt library or tests, a core
             backend: engine_families), a SUBSYSTEMS entry's code or a
             model's wiring (model_wiring), not their catalog entries or a
             new model. The pr tier tests one model of each (npu_test
             plan.py: PR_CHAT's pick, else the family's smallest, in each
             suite its models run), not every model: what tells a family's
             models apart (weights, shapes, quantization, kernels) is in
             their catalog entries and kernels. A family the change also
             reaches another way is in families alone, tested in full, and
             so is a draft family whose frontend serves two kinds of drafter
             (TWO_DRAFTER_FAMILIES: one model would test one kind); one with
             a model in kernel_models is tested through that model instead
             (plan.py). Empty on every other event
  kernel_models
             comma-separated NPU catalog entries (model ids), sorted, that a
             pull request or a merge queue entry tests its changed kernels
             on: for each changed kernel output, the smallest model a runner
             runs that loads it (download_size: its catalog size, plus its
             base_model's for a draft package; then its id), unless a model
             the run tests anyway loads it (one of a family in families, a
             new model). A changed file under src/xclbins/<folder>/ is the
             dev-kit build output (artifact) kernel_assignment.json puts in
             its slot (of an artifact of several designs, the design of the
             slot's name: slot_outputs), else its content at the head
             (identical files are one output); the models that load it are
             those whose slots hold it (kernel_loads: an entry's own slots
             of its folder, its xclbin_folder else its name; for an entry
             with no assignment of its own, such as a draft package that
             names its base's folder, every slot of the folder; a slot the
             engine that runs a model (engines.json) loads only for a draft
             package, verify.xclbin say, the draft package's alone:
             DRAFT_ONLY_SLOTS, UNDRAFTED_SLOTS), or for any other file every
             model of its folder (xclbin_folder_models). So the Qwen3.5-2B
             lm_head that qwen3.5:2b, minicpm-v-4.7-moe:35b-a3b and
             qwen3.6-moe:35b-a3b ship runs on qwen3.5:2b alone, a change to
             Qwen3.5-4B-NPU2's lm_head on qwen3.5:4b, and one to its
             verify.xclbin on qwen3.5-dflash2:4b. The pr tier requires
             each (npu_test plan.py), in every suite of its kind and
             downloaded whatever its size, as a new model, and it stands for
             its family (one_model_families). The other models that load a
             changed output go untested until the nightly, which tests every
             model. When an output cannot be mapped (kernel_assignment.json
             unreadable at the head, a file's content unknown), one model
             per family of every model that loads a changed kernel instead,
             the smallest of each (one_kernel_model_per_family; plan.py
             preferred PR_CHAT's pick, which this file cannot import); a
             reason line says so. Empty on every other event, which names
             their families in families
  asr_full   true when speech-recognition code changed, so the pr tier runs
             the whole ASR evaluation set
  suites     "all", or the comma-separated npu_test suites the change can
             affect when every changed file is scoped to some (an ASR-only
             change runs asr, a d3-only change runs decision); "none" when
             every changed file is oga-hipep code, a GPU catalog entry or a
             test of the shutdown suite, which no NPU job runs, and when
             run_tests is false; a change to a
             model_list.json field outside its model entries, such as
             model_path, gives "all"
  hipep      true when the change can reach an oga-hipep model, which Test
             Windows HIPEP runs on the GPU: when a changed file is oga-hipep
             code, a GPU catalog entry, the frontend of a family with a GPU
             entry, a test of the chat, api and shutdown suites that job
             runs, or shared code on its path (HIPEP_SHARED: the server, the
             command line, flm pull, the AutoModel dispatch, chat templates,
             the Windows build, the npu_test harness and the job itself;
             build-and-test.yml only when the jobs on that path change,
             bat_hipep_change), or when the changed files are unknown or
             none. Not merely because every NPU suite runs: shared NPU code,
             the dev kit and the CI that only selects tests do not reach the
             GPU
  hipep_smoke
             the oga-hipep models Test Windows HIPEP tests on a pull request,
             a merge queue entry or a push to main (Decision.hipep_smoke):
             the smoke model, HIPEP_SMOKE_MODEL, and the smallest oga-hipep
             model of each family the change reaches on the GPU path
             (hipep_families; a pick with new weights is left to the
             required models, hipep_models), comma-separated. Empty when the job does not
             run; when the change's reach is not known file by file (the
             changed files unknown or none, a catalog that cannot be compared
             or whose fields every entry reads: hipep_full), when it then
             tests the whole GPU panel; and on every other event: the nightly
             tests the panel and the full tier (the STX Halo's every 7 days,
             or the night after a change that needs it)
  hipep_core_only
             the smoke model when it runs only as a stand-in for shared code
             (hipep_smoke, and no touched family's model is it): Test Windows
             HIPEP runs its core cases alone, leaving its variant cases to
             the nightly. Empty otherwise, and when the change touches the
             oga-hipep backend's own code (GPU_BACKEND_CODE) or the tests of
             the suites that job runs (gpu_suite_test): then every case
  source     true when the models-from-source and model-extension builds and
             their tests can see the change (SOURCE_BUILD and the src/include
             headers source_build_headers finds): the Gemma4e engine compiled
             from src/detail, the Gemma4-open bundle and what builds or loads
             them; build-and-test.yml only when a job on their path changed
             (bat_source_change). Anything else is in the prebuilt-engine
             packages the other test jobs test. True when the changed files
             are unknown or none
  new_models comma-separated NPU catalog entries (model ids) the change adds,
             or whose weights it points at another package (name or url):
             entries no runner has yet. The test jobs download them whatever
             their size, outside the pr tier's download budget, and fail if
             they cannot; only entries an NPU2 (aie2p) runner can run. Each
             adds every suite of its kind to suites (model_suites: chat,
             prefix_cache and api for a chat model, asr too with audio; its
             own suite for a decision, embedding or transcription model)
  hipep_models
             comma-separated oga-hipep entries (model ids) with weights no
             runner has yet: entries the change adds, whose download fields
             (DOWNLOAD_FIELDS) or downloaded files' model_info.json records
             (download_records) it changes, that it
             moves onto the oga-hipep backend, or that it edits and that have
             no family to stand for them. Test Windows HIPEP requires
             them, as the NPU jobs do new_models: downloaded whatever their
             size, and a failure if they cannot be
  hipep_families
             comma-separated families Test Windows HIPEP treats as touched:
             the families with a GPU entry whose code the change reaches on
             the GPU path (gpu_path_families: their frontend, an oga-hipep
             file that names them), and the families of the oga-hipep
             entries the change edits without new weights (a capability, a
             context length). Such an edit tests its family's smallest model
             (hipep_smoke), not every edited entry: an edit to many entries
             at once would otherwise re-verify and test each, holding the one
             STX Halo for hours. A family the change reaches only through NPU
             code (an engine library or header, its kernels, its NPU catalog
             entries, its tests) is not touched there: the oga-hipep backend
             loads none of it
  devkit     true when a change needs a dev-kit job: code under flm-dev-kit/
             (the kernel, engine, converter and pybind sources, built by their
             own jobs), a src/lib/xrt file the dev kit links (libaiebu.a,
             aiebu_static.lib, any library its engines' -L order can pick
             up, except the libraries the engines.json units build: those
             are the dev kit's output, which a swap commits), hrx-integration/ (the HRX engine builds fetch the pinned
             package with it), or the CI the dev-kit jobs run (DEVKIT_CI:
             .github/workflows/devkit-*.yml, .github/actions/devkit-*, the
             script/ci files and build-and-test.yml's dev-kit jobs, except
             devkit-aie-image.yml and the bench CI, BENCH_CI), which gets a
             smoke build when no dev-kit source changed (devkit_engines).
             The code that only decides what runs or reports on it selects
             none by itself (DECIDERS: this file, the detect-changes action
             and the resolver of main's packages; the manifest selector, the
             carried verdict and the CI unit tests are
             OUTSIDE_BUILD_AND_TEST, the npu_test harness no dev-kit CI);
             documentation under
             flm-dev-kit/ counts as nothing, as for the product. Nothing in
             the product consumes flm-dev-kit/ yet, so those paths select no
             product suite or family: a change only there runs no product
             suite of its own (run_tests false); when it is engine or
             kernel source, the portable packages build with its binaries
             staged in and their tests run for it (devkit_stage). The
             product files
             above keep their product rules. The kernel build image selects
             nothing: docker/aie-build* (its Dockerfile, kernel check and
             pinned PDIs), flm-dev-kit/FLM_Xclbin/toolchain.lock and
             devkit-aie-image.yml are built and tested by
             devkit-aie-image.yml, which checks the pull request's image.
             The dev-kit kernel jobs (devkit-xclbins.yml) build in the
             digest FLM_Xclbin/toolchain.image pins when that file exists (a
             change to it is the xclbin area); otherwise in
             aie-build:<toolchain hash>, built in the run when it is not
             published, so a pull request that also changes a kernel builds
             it with its own toolchain.lock and Dockerfile
  devkit_catalog
             true when a file the dev-kit catalog check (devkit_check.py's
             catalog rules: what src/ ships against the dev kit's JSON)
             reads changed: src/model_list.json, src/xclbins/, src/lib/,
             flm-dev-kit/FLM_DLL/engines.json or FLM_Xclbin/
             kernel_assignment.{json,md} or build_units.json, a kernel host
             program or route viewer (XCLBIN_NO_BITSTREAM: for the notice
             check of an added one), or the changed
             files are unknown. Runs devkit-static (as devkit does) and
             nothing else: no product suite, dev-kit build or staging
  devkit_areas
             comma-separated dev-kit areas the change touches, from xclbin,
             dll, converter, pybind and launchlib, plus the areas that build
             from a changed file of another area, of src/lib/xrt or of
             hrx-integration/, and xclbin for a shipped kernel
             (src/xclbins/<folder>/<slot>), which devkit-xclbins
             rebuilds from its sources to compare (devkit_xclbin_plan.py);
             every area when the changed files are unknown, a changed dev-kit file
             is in none of them, or the dev-kit CI changed (DEVKIT_CI, a
             smoke build when no dev-kit source changed: devkit_engines). A
             kernel host program or route viewer (XCLBIN_NO_BITSTREAM)
             selects none
  devkit_families
             comma-separated catalog families whose dev-kit engines the change
             rebuilds from changed source, whose libraries are staged into
             the product builds (devkit_stage): from
             flm-dev-kit/FLM_DLL/engines.json, a change under
             detail/<engine>/ or its include/models/<x>/ headers gives the
             engine's families and those of every engine that uses it; a
             change to anything else that builds into the engines (the
             shared units, the common headers, cmake/, the build
             scripts, a src/lib/xrt library they link) or an unknown change
             gives every engine's families. Per-model helper scripts
             (build_<model>.sh), model_list*.json, FLM_DLL/common/ and
             tests/, and an engine's tools/ and host_ref/ programs
             (DEVKIT_DLL_NO_BUILD) give none; an
             engines.json change gives the engines whose entry changed (a
             new engine's). The dev-kit CI gives none: it runs the dev-kit
             builds (every area, a smoke build without dev-kit source:
             devkit_engines) to exercise them, but stages nothing, as
             no source changed (a swap of every binary for a CI change
             would be noise, and no verified swap can come with a change
             to the CI that checks it). Empty when no dev-kit engine is
             touched
  devkit_runtimes
             comma-separated runtimes whose dev-kit engines devkit-engines
             builds and devkit-stage stages: "xrt,hrx", or "hrx" when the
             dll area is selected only by the pinned HRX package
             (hrx-integration/, HRX_PIN), which no XRT build reads. Product
             builds and suites are not narrowed by it
  devkit_engines
             the engines devkit-engines builds after the shared priority
             units (flm-dev-kit/FLM_DLL/detail directory names, comma-
             separated), when the dll area is selected: those devkit-stage
             stages (every engine serving one of devkit_families, as
             devkit_overlay.units_to_overlay picks them) and the changed
             engines and every engine that uses them (engines.json "uses";
             an engine serving no family is built, not staged). "smoke"
             when the dev-kit CI alone, bar the engine build CI, selected the
             dll area (devkit_smoke):
             devkit_engine_shards.py builds the engines
             devkit_engine_seconds.json measures fastest, on each OS the
             XRT build as one job of one engine and the HRX build as two
             shards of one engine each and their assembly. Those are the
             two shapes a pull request's own build takes, so a CI change
             runs the plan, the build actions and their checks, the shard
             artifacts, the assemble job and the uploads without building
             every engine. What only a build of every engine shows (an
             engine the change breaks) shows on the nightly, which builds
             every engine and kernel whatever changed
             (devkit-engines-main, devkit-xclbins-main). "all" when
             devkit_families holds every engine's families (shared code, a
             library the engines link, the HRX pin, an unknown change) or
             is empty while dev-kit source selected the dll area (files
             that build into no engine library; an engine serving no
             family on its own), so a partial build always comes with
             staging, and every engine it does not build ships from
             src/lib; also when the engine build CI changed, alone or beside
             dev-kit engine source (ENGINE_BUILD_CI: devkit-engines.yml, the
             devkit-build-lib-* actions, devkit_symbol_clash.py, the shard
             planner devkit_engine_shards.py and its timings, the Windows
             dependencies: setup_windows_deps.ps1, windows-deps/). Empty
             when the dll area is not selected
  devkit_stage
             true when a pull request's run (and the dev-kit full refresh)
             stages dev-kit files into its product builds (build-and-test.yml
             devkit-stage, .github/script/ci/devkit_stage.py): the dll area
             with devkit_families, or the xclbin area selected by kernel
             source or anything else but the dev-kit CI and shipped kernels
             (which are only rebuilt to compare). Which kernels are staged
             the kernel build decides (the models whose kernel source or
             assignment changed). The product builds then wait for
             devkit-engines when devkit_families is set and for
             devkit-xclbins (a canary or compare-only kernel build beside
             engines that stage included: this output does not tell it
             from a staged one). The engine build of a run with no
             devkit_families, and every dev-kit build of a run where this
             is false, is a -check caller's (devkit-engines-check,
             devkit-xclbins-check), which they do not wait for. The Linux
             and Windows, XRT and HRX portable packages build even when
             run_tests is false (suites "none") and their test jobs run
             the union of the product's selection and the staged files'
             (devkit_stage.py).
             After a swap commit (the newest commit carrying the
             Devkit-Swap-Run trailer), false unless the files changed since
             it would stage something by themselves (after_swap): a review
             fix or a merge of main then tests the committed binaries
             instead of rebuilding them, or nothing when the head carries
             the swap's verdict (swap_carried)
  devkit_bench
             true when the dev-kit perf and accuracy benches
             (devkit-bench.yml, which Build and Test's devkit-bench job
             calls on a pull request) run: devkit_bench_select.py picked a
             model to bench, that is a model's own code changed (its
             engine's code or headers, a kernel only its lineage uses) or
             the change names a tag (added to engines.json, to the NPU
             catalog, or an added or changed kernel_assignment.json entry).
             Shared dev-kit code or kernels alone pick none: false, and
             the nightly benches cover them. When the selection cannot be
             made (devkit_bench_select.py's unknown cases, or the changed
             files are unknown), false as well, and the change counts as
             shared (devkit_bench_shared). An include/models directory no
             engine owns fails the job (ConfigError)
  devkit_bench_models
             the models devkit_bench_select.py picked, a JSON list in bench
             order (new catalog tags first, then smallest first), uncapped:
             select_models.py benches the first PR_CAP. Empty when
             devkit_bench is false or the selection is unknown
  devkit_bench_shared
             true when the selection found shared dev-kit code or kernels
             among the changes, or could not be made while engine or kernel
             source changed (devkit_bench_source): the nightly benches every
             engine first after such a change
  devkit_bench_source
             true when a changed file is dev-kit engine or
             kernel source, that is a code or build-input file under
             flm-dev-kit/FLM_DLL/ or flm-dev-kit/FLM_Xclbin/ (sources,
             Makefiles, CMakeLists, iron/ Python, build_units.json,
             kernel_assignment.json, engines.json, the RTP lock and
             toolchain.image), and Build and Test stages something for it to
             bench (devkit_stage). Documentation, images and licence files,
             the FLM_DLL files no engine compiles (DEVKIT_DLL_NO_BUILD: the
             per-model helper scripts, model registries, common/, tests/,
             engine tools/ and host_ref/), the kernel host programs and
             route viewers (XCLBIN_NO_BITSTREAM), SmolVLA's kernels
             (DEVKIT_XCLBIN_UNSTAGED), the kernel build image and its
             toolchain.lock (DEVKIT_ONLY: devkit-aie-image.yml tests those),
             the converter, pybind and launchlib, the product, and CI-only
             changes (.github/, the dev-kit and bench CI included) give
             false. Unknown changed files give true, as everything else here
             does (devkit_bench stays false for them); no changed files give
             false (nothing changed to bench).
             The nightly benches run when it is true between their baseline
             and the night's commit (devkit-bench resolve.py)
  swap_verified
             true with --swap-verified true: the head is a dev-kit swap
             commit devkit_swap.py verify accepted (it holds exactly the
             binaries an earlier Build and Test run of its parent built and
             NPU-tested), or carries the verdict of one (swap_carried).
             Everything else is then off: run_tests false,
             suites "none", no family, model, dev-kit area, staging or bench;
             devkit_catalog true, so devkit-static still checks the catalog
  swap_carried
             with --swap-carried <sha>: the swap commit whose verdict the
             head, no swap commit itself, carries (devkit_swap.py verify
             --carry: that swap commit verifies, and nothing the head
             changed since needs a test: main's content and git's clean merge
             of main, documentation, CI unit tests and other files no Build
             and Test job uses). The reasons and summary say "carried from
             swap <sha>". Empty otherwise
  deb        true when a pull request's (or a merge queue entry's) run
             builds the Ubuntu 24.04 .debs:
             a changed file is a .deb input (DEB_INPUTS: debian/, the
             third-party notices the .deb ships, the package check, the Linux
             build that makes it, src/CMakeLists.txt, CMakePresets.json and
             src/cmake/, whose non-portable branches only the .deb
             configures), or the changed files are unknown or none
             (tests more, as everywhere here). Pushes, the nightly and
             dispatches build that .deb whatever changed, and the weekly run
             and a release every distribution's (.github/script/ci/
             package_plan.py); a verified swap commit builds nothing
  msi        true when a pull request's or its merge queue entry's run
             gives its MSI the hosted MSI smoke test (build-and-test.yml
             msi-smoke): a changed file is an MSI input (MSI_INPUTS:
             src/wix/, the src/inno files get_files.bat copies, the
             third-party notices, the MSI and Windows build workflows and
             actions, msi_smoke.py), or the changed files are unknown or
             none. Every other run smoke-tests the MSI it builds whatever
             changed; a verified swap commit builds none
  build      false only with --event pull_request when no changed file is a
             build input (builds_from: everything but NO_BINARY and the CI
             files outside build_closure) and nothing else asks for a build
             of the pull request's own (models-from-source, deb, msi,
             dev-kit staging): its packages would be main's, so Build and
             Test may test the ones a main run built (its "Find main's
             packages" step, which also checks what main changed since; not
             named here, so this file's build closure does not take that
             script in). Build and Test acts on main's copy's answer, never
             the pull request's (--build-judge, its step "Judge the build
             from main's copy"): there the code that decides the reuse
             (DECIDERS) is no build input, nor the CI no build runs
             (build_closure, judged: a script only a comment names is
             none), and build-and-test.yml one only when a job that
             builds a package changed (bat_build_change). This copy's own
             answer, which counts DECIDERS and build-and-test.yml as build
             inputs whatever changed, and every CI file a build names,
             stands in while main has no --build-judge.
             True for unknown or no changed files and for every other event
  api_modules
             comma-separated API test modules the change adds or edits: the
             src/test/openai_api_test/test_*.py module names, and
             openai_usage for src/test/openai_usage/test_usage_contract.py.
             The api suite runs every case of theirs but the manual ones on
             the pull request, whatever its tier (run_all.py --all-tiers),
             so a new or changed case runs on the pull request that adds it.
             Empty when none changed or the changed files are unknown
  families_only
             "true" on a pull request or its merge queue entry whose product
             files are all confined to the model families they name
             (Decision.families_only): the pr tier tests those families
             (families, one_model_families, kernel_models) and the required
             models alone. A new model's lines in the shared registries and
             engine link list count as confined to its families
             (model_wiring; a speech family's do not), and comment-only
             Python and dev-kit build timings as no change (drop_unchanged):
             see below
  panel      "server" on a pull request or its merge queue entry whose
             change reaches beyond the families it names (code no family
             owns, the tests and harness, speech code, every dev-kit
             engine), "http" when that is the HTTP plumbing alone
             (HTTP_PANEL): every product test job's chat suite runs that
             panel (npu_test plan.py PANELS), not one model of every family
             (Decision.panel). "model" instead of "server" on a pull
             request that touches model families (families,
             one_model_families, kernel_models, new_models, devkit_families)
             and reaches beyond them only through code no family owns
             (UNCONFINE_KINDS "shared": a model's pull request that also
             edits, say, src/include/minja/minja.hpp, the Jinja engine every
             chat template goes through; no test or harness file, no speech
             code, asr_full false, not every dev-kit engine), none of it the
             HTTP plumbing (HTTP_PANEL's four headers), which keeps "http" alone
             and "server" beside other such code, so the suites keep their
             fixed models for it: the product test jobs run one stand-in
             model, qwen3:0.6b (PANELS["model"]), in chat, api and
             prefix_cache, beside the touched families and the new models
             (in prefix_cache the new models only), and no other suite's
             fixed models, serving's included: the rest of the server code
             the serving suite tests (the NPU queue, /api/cancel,
             /v1/models) beside a model change is the nightly's to test
             (Decision.model_panel). Empty when the change is confined to its
             families (families_only) or its reach is not known file by file
             (tier_block), and on every other event (a push, the nightly, a
             dispatch), which keep the whole tier
  test_models_list
             the models the pull request's Test models line names (its
             description, --pr-body-file: a line "Test models: a, b"; see
             "The Test models line" below), the catalog's ids in the line's
             order, each the line marks "(full api)" followed by
             FULL_API_MARK: every test job then tests exactly its models
             among them and those the change gives new weights (the outputs
             below), in the suites the change reaches, and none of the
             selection outputs above (families, one_model_families,
             kernel_models, families_only, panel, hipep_smoke's,
             devkit-stage's), which still say what the usual selection
             would test: the report (--test-models-report) says what of it
             no listed model covers. Its merge queue entry checks it, its
             order and marks too, against its pull request's run
             (--test-models-guard). Empty without a line, and on every event
             but a pull request and its merge queue entry: every output is
             then as it was
  test_models
             with a Test models line, the NPU models the NPU test jobs
             (Linux and Windows, XRT and HRX) test, as their models and
             required models: the line's NPU models, then new_models. Empty
             without a line, or when there are none: those jobs test nothing
  test_models_api
             with a Test models line, test_models for the api suite of the
             XRT test jobs (npu_test run.py --api-line), each model that
             keeps the whole api contract wherever it stands followed by
             FULL_API_MARK: one the line marks "(full api)", one of
             new_models, one whose catalog entry the change edits
             (models_full_api). Those jobs run the whole contract on the
             first model of each family they run and the core cases on its
             later ones (on one of the nightly's api list,
             test_response_shape), draft models aside (line_api_table).
             Empty without a line, and with --api-line-cap off (the
             repository variable CI_API_LINE_CAP), which runs the whole
             contract on every model, as before the cap
  test_models_hipep
             with a Test models line, the oga-hipep models Test Windows
             HIPEP tests: the line's, then hipep_models; none, and that job
             runs on no machine
  test_models_source
             with a Test models line, the models-from-source jobs' own models
             (SOURCE_TEST_MODELS) it names; none, and they do not run. The
             model-extension jobs test their own model, which no catalog
             lists, and so never run with a line
  test_models_bench
             with a Test models line, the dev-kit benches' picks
             (devkit_bench_models) among test_models, a JSON list in bench
             order; empty when there is none, and the benches do not run
  npu        with --npu-judge or --queue-judge only, main's copy judging
             (add_npu): "false" when the pull request (--npu-judge) or its
             merge queue entry (--queue-judge) builds no package and runs no
             NPU test job, though run_tests is true. A pull request's every
             changed file that counts is CI no package build or NPU test job
             runs; an entry's may also be NPU test code (NPU_TEST_FILES: the
             npu_test harness and suites, the test assets, the API test
             scripts) when the GitHub API shows its pull request's own run
             tested its head on the NPU (pr_npu_run: --queue-ref, with
             GH_TOKEN). "true" otherwise, and for any other event
  summary    one line for the job log

A pull request (--event pull_request) reads two kinds of change by their
content, both sides from git, where every other event goes by the path; its
merge queue entry (--event merge_group) is decided as the pull request is,
here and in every output but build and npu (Decision.pr_selection), so the
queue tests what the pull request tested, on the tree main will have, when
it tests at all (npu). A
new model's wiring (model_wiring: nothing but registrations and #includes
changed in src/common/AutoModel/builtin_frontends.cpp or
builtin_backends.cpp, nothing but engine libraries in src/CMakeLists.txt's
FLM_ENGINE_LINK_LIBS) reaches the families whose lines changed, as their
engine or frontend would (speech code's: the whole ASR set and the server
panel too), not every suite, the server panel, Test Windows HIPEP (but for
a family with an oga-hipep entry) or the models-from-source jobs (but for a
library they build or link against it) as code no family owns. A change
that leaves what every build, test and dev-kit job runs the same counts as
none (drop_unchanged): a Python file's comments or formatting (the same
syntax tree and tokens), the seconds in devkit_engine_seconds.json and
devkit_xclbin_seconds.json.
Anything else in those files, a wiring change that reaches no family the
head catalog lists, and no git base (--files without --base) keep the
path's rules (a registry or the link list is then code no family owns:
beside the families a pull request touches, the stand-in panel, model;
beside a family speech code serves, speech code too, which its wiring
read would be: the server panel and the whole ASR set, add_unread_wiring).
A push to main and every other event always do: a push the queue did not
test (a bypass) runs the NPU tier whole on Linux, and the NPU and HIPEP
tiers whole on Windows but for each Windows NPU test job (Test Windows
HIPEP among them) its pull request's last NPU run passed on the tree it
pushes (build-and-test.yml's carried push: the delta is documentation and
that run's verified dev-kit swap), and the nightly's full tier, now the
only run that tests every family whatever changed, is the net for what a
pull request's selection leaves out. On Windows that net is narrower than
the full tier: chat on every model, every api case on 2 models (npu_test
suites/api.py NIGHTLY_WINDOWS_FULL_API) and the core and os cases on the
other 7 of its api list, pressure on 2 chat models a night from a weekday
rotation of 12 (npu_test plan.py PRESSURE_NIGHTLY_ROTATION), and what its
nightly net adds from the pushes since the last nightly (the api core
cases of up to 6 models a carried push ran api on in Linux XRT, and up to
2 models a push hammered on Linux and not on Windows, hammered first in
those 2 slots, so a weekday's rotation models give theirs up to them, and
after Sunday's soak model, which keeps its slot, in the one left); the
dev kit, which no merge queue run builds, is built by the push to main
(devkit-engines-main: every engine for the engine build CI, the timings
among it, a smoke build for the rest of the dev-kit CI) and whole by the
nightly, and the CI unit
tests run on every event (for every change but one of documentation alone
or a verified swap commit's binaries: ci-checks' scope).

When in doubt it tests more: an all-zero or missing base (a new branch), or a
range git cannot diff (shallow clone, force-push), counts as "everything
changed" (every dev-kit area too). It still names no families then: the pr tier already runs one model
of every engine, and testing every model of every family is the nightly job.

A pull request's Test models line (see the test_models outputs) is read
from its description, which Build and Test's changes job writes to a file
(--pr-body-file), on a pull request and its merge queue entry only; with
it, --test-models-report writes the report of what the jobs test and what
of the usual selection no listed model covers, which the job summary shows
and test-models-comment.yml posts on the pull request (--test-models-comment
renders that comment, with the default branch's copy of this file). A merge
queue entry with a line runs --test-models-guard, which fails it when its
pull request's last run on its head tested another list ("The Test models
line").

Standard library only; --files skips git for the file list, for tests. Its
only GitHub API reads are for --queue-judge with --queue-ref (pr_npu_run)
and for --test-models-guard (models_line_guard: the pull request's head, its
runs on it and its comments).
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import io
import json
import math
import os
import posixpath
import re
import subprocess
import sys
import time
import tokenize
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from typing import Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_LIST = "src/model_list.json"
MODEL_INFO = "src/model_info.json"
# devkit_swap.py TRAILER_RUN: marks a swap commit (after_swap).
SWAP_TRAILER = "Devkit-Swap-Run"
# A full commit id (--swap-carried).
SHA = re.compile(r"^[0-9a-f]{40}$")

# The path tables below also live in .github/ci/manifest.yml, which
# ci_select.py runs in shadow until it replaces them: change a rule here and
# there together. While in shadow, a difference fails a pull request only when
# it changes the selector side; otherwise ci-checks' "Manifest selector drift"
# step warns (test_select.py decides a path both ways).

# Files that are never built, packaged or read by a test. A change made only
# of these skips the NPU tests. THIRD_PARTY_NOTICES.txt is not here: the
# packages ship it.
NON_CODE = re.compile(
    r"^(docs/"
    r"|assets/"                 # README images and the like, at the repo root
    r"|src/tb_files/"
    r"|src/iceCream\.jpg$"
    r"|\.github/ISSUE_TEMPLATE/"
    r"|\.github/(PULL_REQUEST_TEMPLATE[^/]*|CODEOWNERS|FUNDING\.yml)$"
    r"|(.*/)?\.gitignore$|\.mailmap$"
    r"|.*\.md$"
    r"|.*~$)",                  # editor backups such as src/home_install.sh~
    re.IGNORECASE)

# The FLM dev kit: kernel, engine, converter and pybind sources, built and
# tested by dev-kit jobs of their own. No product
# build reads them yet, so they select no product build or suite (a product
# change that starts consuming one must add it to the product rules here).
# Area -> the prefix that selects it, in output order.
DEVKIT_ROOT = "flm-dev-kit/"
DEVKIT_AREAS = (
    ("xclbin", "flm-dev-kit/FLM_Xclbin/"),
    ("dll", "flm-dev-kit/FLM_DLL/"),
    ("converter", "flm-dev-kit/FLM_Q4NX_Converter/"),
    ("pybind", "flm-dev-kit/FLM_Pybind/"),
    ("launchlib", "flm-dev-kit/aie2p-launchlib/"),
)


ALL_DEVKIT_AREAS = frozenset(area for area, _ in DEVKIT_AREAS)

# Areas that build from another area's files, beyond the one their prefix
# selects: dev-kit path pattern -> the extra areas it selects.
DEVKIT_ALSO = (
    # FLM_Pybind/SmolVLA/Makefile: HOST_COMMON_DIR := ../../FLM_Xclbin/host_common.
    (re.compile(r"^flm-dev-kit/FLM_Xclbin/host_common/"), {"pybind"}),
    # aie2p-launchlib/whisper_encoder/tools build from FLM_Xclbin/Whisper.
    (re.compile(r"^flm-dev-kit/FLM_Xclbin/Whisper/"), {"launchlib"}),
    # launchlib and its trials include FLM_DLL/include and
    # FLM_DLL/cmake/flm_xrt_win.cmake; whisper_encoder/Makefile builds
    # FLM_DLL/detail/{q4nx,whisper_npu}.
    (re.compile(r"^flm-dev-kit/FLM_DLL/(include/|cmake/|detail/(q4nx|whisper_npu)/)"), {"launchlib"}),
    # The host builds of MiniCPM_V/decoding, Hy_MT2_1.8B/{decoding,
    # prefill_overlay} and minicpm_ocr/{decoding,vision_overlay} compile
    # against FLM_DLL/include and detail/{q4nx,hunyuan_npu,minicpm_ocr_npu}.
    (re.compile(r"^flm-dev-kit/FLM_DLL/(include/|detail/(q4nx|hunyuan_npu|minicpm_ocr_npu)/)"), {"xclbin"}),
    # The RTP address lock records what the engines hard-code: a change to it
    # goes with an engine change (devkit_check.py requires one), so it
    # rebuilds the kernels whose stanza changed (devkit_xclbin_plan.py) and
    # the engines.
    (re.compile(r"^flm-dev-kit/FLM_Xclbin/rtp_addresses\.lock\.txt$"), {"dll"}),
)

# Product files the dev kit builds from (it reads them by relative path), so
# a change to one also selects these dev-kit areas. The prebuilt aiebu is
# linked by the dev-kit engines (libaiebu.a; aiebu_static.lib through
# FLM_DLL/cmake/flm_xrt_win.cmake), every FLM_Xclbin host build, SmolVLA and
# launchlib. The dev-kit engine Makefiles also put -L../../../../src/lib/xrt
# ahead of their own build/lib, so any library there can stand in for a unit
# they link. This lasts until libaiebu.a is vendored into
# flm-dev-kit/FLM_DLL/external_libs. A library an engines.json unit builds
# (engine_library_files) is not an input here: it is the dev kit's own output,
# which a swap commits, and counting it would make every push after a swap
# rebuild and stage every engine (devkit_from_product).
DEVKIT_FROM_PRODUCT = (
    (re.compile(r"^src/lib/xrt/(libaiebu\.a|aiebu_static\.lib)$"), {"xclbin", "dll", "pybind", "launchlib"}),
    (re.compile(r"^src/lib/xrt/[^/]+$"), {"dll"}),
    # The HRX engine builds fetch the pinned package with these scripts
    # (build_manylinux.sh, build.ps1 -Runtime HRX, hrx.mk, cmake/flm_hrx.cmake).
    (re.compile(r"^hrx-integration/"), {"dll"}),
    # setup_windows_deps.ps1 builds xrt_coreutil.lib from these files, and
    # devkit-build-lib-win (devkit-engines.yml's Windows jobs) keys its C:\dev
    # cache on them.
    (re.compile(r"^\.github/windows-deps/"), {"dll"}),
)

# The pinned HRX package (hrx-integration/: hrx-release.env and the fetch
# scripts). Only the HRX builds read it: the dev-kit engines through
# build_manylinux.sh, build.ps1 -Runtime HRX, hrx.mk and cmake/flm_hrx.cmake,
# never the XRT ones (build.sh, build.ps1 -Runtime XRT). When nothing else
# selects the dll area, devkit-engines builds and devkit-stage stages the HRX
# engines alone (devkit_runtimes "hrx"): a rebuilt XRT library, not byte for
# byte the committed one, would only ask for a swap of src/lib/xrt. The
# product suites stay as they are (every suite, every package).
HRX_PIN = re.compile(r"^hrx-integration/")

# The files devkit_check.py's catalog rules read: what the product ships
# (src/model_list.json, src/xclbins, src/lib) and the dev-kit JSON describing
# where it comes from. A change to one runs devkit-static (devkit_catalog)
# without selecting a dev-kit area, so no dev-kit build or staging starts.
DEVKIT_CATALOG = re.compile(
    r"^(src/model_list\.json$|src/xclbins/|src/lib/|flm-dev-kit/FLM_DLL/engines\.json$"
    r"|flm-dev-kit/FLM_Xclbin/(kernel_assignment\.(json|md)|build_units\.json)$)")
# A shipped kernel: devkit-xclbins rebuilds the artifact kernel_assignment.json
# maps to its slot and compares the two (report only). It selects the xclbin
# area, but nothing is staged: the product suites test the shipped file, and the
# rebuild comes from sources this change did not touch.
SHIPPED_KERNEL = re.compile(r"^src/xclbins/.+/[^/]+\.(xclbin|switches)$")

# The kernel build image: its Dockerfile, kernel check script and pinned PDIs
# (docker/aie-build*), its versions (toolchain.lock, which would otherwise be
# in the xclbin area) and the workflow that builds it. Each selects the
# dev-kit areas listed and no product build or suite. None:
# devkit-aie-image.yml builds the pull request's image and checks its
# kernels, so a toolchain-only change needs no kernel jobs. When another
# change selects the xclbin area, the kernel jobs (devkit-xclbins.yml) build
# in the digest FLM_Xclbin/toolchain.image pins if that file exists, else in
# aie-build:<toolchain hash> of the pull request's toolchain.lock and
# Dockerfile, built in the run when it is not published.
DEVKIT_ONLY = (
    (re.compile(r"^docker/aie-build[^/]*$|^flm-dev-kit/FLM_Xclbin/toolchain\.lock$"
                r"|^\.github/workflows/devkit-aie-image\.yml$"), set()),
)

# The CI the dev-kit jobs run: their workflows and actions (bar the bench's,
# BENCH_CI, and the kernel build image's, DEVKIT_ONLY), the script/ci files
# (a script a dev-kit job starts to run needs no entry), and build-and-test.yml
# only when one of its dev-kit jobs changed (bat_devkit_change, below). A
# change to it runs every dev-kit area, so it is exercised before it merges,
# but stages nothing into the product builds (devkit_families, devkit_stage).
# Without dev-kit source beside it that is a smoke build (devkit_smoke):
# devkit-engines builds the fastest engines (devkit_engines "smoke"), on
# each OS the XRT build as one job and the HRX build as two shards and
# their assembly, and devkit-xclbins the canary kernels
# (devkit_xclbin_plan.py). That is enough for a CI change, which can break
# the wiring (a plan, a build action, a check, a shard's upload or its
# assembly, the jobs' conditions and inputs): a single job and a build
# split into shards both run, the two shapes a pull request's own build
# takes (an engines closure; every engine, the HRX pin). What only a whole
# build shows (an engine the change breaks) shows on the nightly, which
# builds every engine and kernel whatever changed (devkit-engines-main,
# devkit-xclbins-main); dev-kit source keeps the builds it had
# (devkit_engines). On a pull request, an edit of nothing but the seconds
# in devkit_xclbin_seconds.json (a new kernel build's row), by which
# devkit_xclbin_plan.py only packs the kernel builds into shards, is no
# change at all (drop_unchanged), as for the engine build timings below.
#
# The code that only decides what a run tests, or reports on it, is no part
# of it, so it selects no dev-kit area by itself (DECIDERS): no dev-kit job
# runs this file (devkit_xclbin_plan.py, devkit_stage.py and devkit_overlay.py
# import its tables and helpers, which their unit tests cover), the
# detect-changes action that runs it, or the resolver of main's packages
# (build-and-test.yml "Find main's packages"; not named in full here, so no
# closure takes it in). The rest of that code is OUTSIDE_BUILD_AND_TEST (the
# manifest selector, the carried verdict, the CI unit tests) or not CI the
# dev-kit jobs run (the npu_test harness), and build-and-test.yml's changes
# and summary jobs are outside its dev-kit view.
DECIDERS = re.compile(r"^\.github/(script/ci/(changes|reuse_main)\.py$|actions/detect-changes/)")
DEVKIT_CI = re.compile(
    r"^\.github/(workflows/(build-and-test|devkit-(?!bench)[^/]+)\.yml$"
    r"|actions/devkit(?!-bench)[^/]*/|script/ci/(?!(changes|reuse_main)\.py$))")

# The part of DEVKIT_CI that builds and checks the engines themselves: with
# it changed, alone or beside dev-kit engine source, a pull request builds
# every engine (devkit_engines), not only the ones it stages or the smoke
# build the rest of DEVKIT_CI gets: its flags reach every engine and its
# shards and their assembly only show with many engines. The Windows dependencies
# every Windows engine compiles and links against (setup_windows_deps.ps1
# and windows-deps/, which devkit-build-lib-win lays out) count too, and so
# does the shard planner (devkit_engine_shards.py and its
# devkit_engine_seconds.json), which splits an every-engine build and
# reassembles it. The rest (the other dev-kit jobs) does not change how an
# engine builds. On a pull request, an edit of nothing but the seconds in
# devkit_engine_seconds.json (a new engine's row), or of nothing but the
# comments of a Python file here or in DEVKIT_CI, is no change at all
# (drop_unchanged).
ENGINE_BUILD_CI = re.compile(
    r"^\.github/(workflows/devkit-engines\.yml$|actions/devkit-build-lib-[^/]+/"
    r"|script/ci/(devkit_symbol_clash\.py|devkit_engine_shards\.py|devkit_engine_seconds\.json"
    r"|setup_windows_deps\.ps1)$|windows-deps/)")

# build-and-test.yml is DEVKIT_CI as a file, but most of it (the product
# builds, the NPU test jobs, the bench, changes, which decides what runs, and
# summary, which reports on it) is not what the dev-kit jobs run: a change
# there would build the dev kit and exercise nothing it changed, since
# dev-kit CI stages nothing into the product jobs. So when both sides can be
# read, it counts as dev-kit CI only when its dev-kit view (devkit_bat_view)
# differs between them: job by job, the lines of the jobs DEVKIT_BAT_JOBS
# names (the dev-kit jobs, bar the bench's, which BENCH_CI leaves to engine
# and kernel source), each without comment or blank lines. Not the lines
# outside jobs: (the triggers, env, concurrency, permissions): the dev-kit
# jobs set their own permissions and read none of the env, and the inputs
# they read (release, devkit-full-refresh) only a release or a dispatch
# sets, which a pull request's build would not exercise either. Nor changes,
# whose outputs they read: WorkflowWiring in test_changes.py checks that
# every output a job reads is one the job it needs sets. Comparing views job
# by job, not aligning the two files line by line, also counts a block moved
# into or out of a dev-kit job however long it is. It fails closed (dev-kit
# CI) when a job key is not a plain `  name:` line, or when a dev-kit job
# uses a YAML alias, whose anchor may sit in another job.
BUILD_AND_TEST = ".github/workflows/build-and-test.yml"
DEVKIT_BAT_JOBS = re.compile(r"^devkit-(?!bench)[A-Za-z0-9_-]+$")
WORKFLOW_JOB_KEY = re.compile(r"^  ([A-Za-z0-9_-]+):\s*(#.*)?$")
# A YAML alias (`- *name`, `key: *name`, `[*name]`), not a glob such as src/*.py.
YAML_ALIAS = re.compile(r"(?:^|[\s\[{,:-])\*[A-Za-z0-9_-]+")


class UnknownWorkflowShape(ValueError):
    pass


def workflow_job_of_lines(text: str) -> list:
    """For each line of a workflow, the top-level job it is in, or None
    before jobs: (and on the jobs: line itself). UnknownWorkflowShape when a
    line at a job key's indent under jobs: is neither a plain key nor a
    comment (a quoted or flow-style key), which would put its lines in the
    job above."""
    out: list = []
    in_jobs, job = False, None
    for line in text.splitlines():
        if not in_jobs and re.match(r"^jobs:\s*(#.*)?$", line):
            in_jobs = True
            out.append(None)
            continue
        if in_jobs:
            m = WORKFLOW_JOB_KEY.match(line)
            if m:
                job = m.group(1)
            elif line[:1] not in ("", " ", "#"):
                in_jobs, job = False, None  # a top-level key after jobs:
            elif line.startswith("  ") and not line.startswith("   ") and not line.strip().startswith("#"):
                raise UnknownWorkflowShape(f"job key {line.strip()[:40]!r} is not a plain `  name:` line")
        out.append(job if in_jobs else None)
    return out


def devkit_bat_view(text: str) -> dict:
    """build-and-test.yml as the dev-kit jobs see it: each DEVKIT_BAT_JOBS
    job -> its lines, every one rstripped, comment and blank lines left out.
    A `#` line inside a `run: |` block counts as a comment too; in the
    dev-kit jobs those are all shell comments. UnknownWorkflowShape as
    workflow_job_of_lines, and when a dev-kit job uses a YAML alias."""
    view: dict = {}
    for line, job in zip(text.splitlines(), workflow_job_of_lines(text)):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or job is None or not DEVKIT_BAT_JOBS.match(job):
            continue
        if YAML_ALIAS.search(line):
            raise UnknownWorkflowShape(f"job {job} uses a YAML alias, whose anchor may be in another job")
        view.setdefault(job, []).append(line.rstrip())
    return view


def bat_devkit_change(git) -> Optional[str]:
    """Why a change to build-and-test.yml is dev-kit CI (a dev-kit job
    changed), or None when its dev-kit view (devkit_bat_view) is the same on
    both sides. Fails closed: without git or either side of the file, or
    with a workflow whose jobs cannot be told apart, it is dev-kit CI."""
    base = git.show("base", BUILD_AND_TEST) if git else None
    head = git.show("head", BUILD_AND_TEST) if git else None
    if base is None or head is None:
        return "the changed lines cannot be read"
    try:
        b_view, h_view = devkit_bat_view(base), devkit_bat_view(head)
    except UnknownWorkflowShape as e:
        return str(e)
    for job in sorted(set(b_view) | set(h_view)):
        if b_view.get(job) != h_view.get(job):
            return f"job {job} changed"
    return None


def bat_jobs_changed(git) -> list:
    """The jobs of build-and-test.yml a change touches (for the reason line)."""
    import difflib
    base, head = git.show("base", BUILD_AND_TEST), git.show("head", BUILD_AND_TEST)
    b_jobs, h_jobs = workflow_job_of_lines(base), workflow_job_of_lines(head)
    b_lines, h_lines = base.splitlines(), head.splitlines()
    seen: list = []
    for tag, b_lo, b_hi, h_lo, h_hi in difflib.SequenceMatcher(None, b_lines, h_lines,
                                                              autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        for jobs, lines, lo, hi in ((b_jobs, b_lines, b_lo, b_hi), (h_jobs, h_lines, h_lo, h_hi)):
            for i in range(lo, hi):
                if lines[i].strip() and not lines[i].strip().startswith("#") and jobs[i] and jobs[i] not in seen:
                    seen.append(jobs[i])
    return seen


# The jobs of build-and-test.yml on Test Windows HIPEP's path: the job; the
# Windows XRT build whose zip it installs, and devkit-stage, which stages
# the dev-kit files that build packages; changes, which picks its machines
# and models (Pick HIPEP machines); npu-gate and npu-approve, which gate it
# (its if: reads their outputs, and npu-approve has a HIPEP clause of its
# own). A change only elsewhere in the workflow (another job, a comment)
# runs no HIPEP (bat_hipep_change).
HIPEP_BAT_JOBS = ("test-win-hipep", "build-win-xrt", "devkit-stage", "changes", "npu-gate", "npu-approve")
STEP_ANCHOR = re.compile(r"^(\s*)- &([A-Za-z0-9_-]+)\s*(#.*)?$")
STEP_ALIAS = re.compile(r"^(\s*)- \*([A-Za-z0-9_-]+)\s*(#.*)?$")


def step_anchors(text: str) -> dict:
    """Each `- &name` step anchor of a workflow -> [(line index, the step's
    lines)], in file order, one per definition (a name may be defined again):
    the anchor line without its `&name`, then every line up to the next one
    at or above its indent that is not a comment."""
    lines = text.splitlines()
    out: dict = {}
    for i, line in enumerate(lines):
        m = STEP_ANCHOR.match(line)
        if not m:
            continue
        indent = len(m.group(1))
        block = [f"{m.group(1)}-"]
        for nxt in lines[i + 1:]:
            stripped = nxt.strip()
            if stripped and not stripped.startswith("#") and len(nxt) - len(nxt.lstrip()) <= indent:
                break
            block.append(nxt)
        out.setdefault(m.group(2), []).append((i, block))
    return out


def jobs_view(text: str, jobs) -> dict:
    """build-and-test.yml as some of its jobs see it: None -> the lines
    outside jobs:, and each of jobs -> its lines, a `- *name` step alias
    replaced by the step its name last anchored above it (as YAML binds it),
    every line rstripped, comment and blank lines left out.
    UnknownWorkflowShape as workflow_job_of_lines, and when one of those jobs
    uses any other alias or one no anchor above it defines (a comment, which
    the view leaves out, holds none)."""
    anchors = step_anchors(text)
    view: dict = {}
    for i, (line, job) in enumerate(zip(text.splitlines(), workflow_job_of_lines(text))):
        if job is not None and job not in jobs:
            continue
        expanded = [line]
        if job is not None and not line.strip().startswith("#"):
            alias = STEP_ALIAS.match(line)
            above = [block for at, block in anchors.get(alias.group(2), ()) if at < i] if alias else []
            if above:
                expanded = above[-1]
            elif alias or YAML_ALIAS.search(line):
                raise UnknownWorkflowShape(f"job {job} uses an alias this view cannot resolve")
        for each in expanded:
            stripped = each.strip()
            if stripped and not stripped.startswith("#"):
                view.setdefault(job, []).append(each.rstrip())
    return view


def hipep_bat_view(text: str) -> dict:
    """build-and-test.yml as Test Windows HIPEP sees it: jobs_view of
    HIPEP_BAT_JOBS."""
    return jobs_view(text, HIPEP_BAT_JOBS)


def views_change(b_view: dict, h_view: dict) -> Optional[str]:
    """What differs between two jobs_view views (the first job, by name), or
    None."""
    if b_view.get(None) != h_view.get(None):
        return "a line outside the jobs changed"
    for job in sorted(k for k in set(b_view) | set(h_view) if k is not None):
        if b_view.get(job) != h_view.get(job):
            return f"job {job} changed"
    return None


def bat_hipep_change(git) -> Optional[str]:
    """Why a change to build-and-test.yml reaches Test Windows HIPEP, or None
    when its HIPEP view (hipep_bat_view) is the same on both sides. Fails
    closed: without git or either side of the file, or with a workflow whose
    jobs cannot be told apart, it reaches it. ci_select.py calls it too."""
    base = git.show("base", BUILD_AND_TEST) if git else None
    head = git.show("head", BUILD_AND_TEST) if git else None
    if base is None or head is None:
        return "the changed lines cannot be read"
    try:
        b_view, h_view = hipep_bat_view(base), hipep_bat_view(head)
    except UnknownWorkflowShape as e:
        return str(e)
    return views_change(b_view, h_view)


# The jobs of build-and-test.yml on the models-from-source and
# model-extension path (source): those whose lines read detect-changes'
# source output (SOURCE_OUTPUT: the source and extension builds and tests,
# and npu-approve, which asks approval for them), and the jobs they need:
# the portable builds the extension bundles build against, devkit-stage,
# which stages into the source builds, and npu-gate. Not changes, which only
# passes the output on (WorkflowWiring in test_changes.py checks that every
# output a job reads is one changes sets). Read from the workflow, so a new
# source job needs no entry here. A change only elsewhere in the workflow
# (a product test job, summary, a comment) runs no source job
# (bat_source_change).
SOURCE_OUTPUT = re.compile(r"\bneeds\.changes\.outputs\.source\b")
JOB_NEEDS = re.compile(r"^    needs:[ \t]*([^#]*?)[ \t]*(#.*)?$")


def workflow_jobs(text: str) -> dict:
    """Each job of a workflow -> its lines (UnknownWorkflowShape as
    workflow_job_of_lines)."""
    out: dict = {}
    for line, job in zip(text.splitlines(), workflow_job_of_lines(text)):
        if job is not None:
            out.setdefault(job, []).append(line)
    return out


def job_needs(lines: list) -> set:
    """The jobs a job's `needs:` names: one, a flow list or a block list."""
    for i, line in enumerate(lines):
        m = JOB_NEEDS.match(line)
        if not m:
            continue
        names = set(re.findall(r"[A-Za-z0-9_-]+", m.group(1)))
        if not names:
            for nxt in lines[i + 1:]:
                if not re.match(r"^      - ", nxt):
                    break
                names.add(nxt.split("- ", 1)[1].split("#", 1)[0].strip())
        return names
    return set()


def source_bat_jobs(text: str) -> set:
    """The jobs on the models-from-source path in a workflow (see above)."""
    jobs = workflow_jobs(text)
    readers = {job for job, lines in jobs.items()
               if any(SOURCE_OUTPUT.search(l) and not l.strip().startswith("#") for l in lines)}
    out = set(readers)
    for job in readers:
        out |= job_needs(jobs[job])
    return out - {"changes"}


def bat_source_change(git) -> Optional[str]:
    """Why a change to build-and-test.yml reaches the models-from-source and
    model-extension jobs, or None when its view of the jobs on their path
    (source_bat_jobs of either side, jobs_view) is the same on both sides.
    Fails closed as bat_hipep_change, and when no job of either side reads
    the source output. ci_select.py calls it too."""
    base = git.show("base", BUILD_AND_TEST) if git else None
    head = git.show("head", BUILD_AND_TEST) if git else None
    if base is None or head is None:
        return "the changed lines cannot be read"
    try:
        jobs = source_bat_jobs(base) | source_bat_jobs(head)
        if not jobs:
            return "no job reads the source output"
        b_view, h_view = jobs_view(base, jobs), jobs_view(head, jobs)
    except UnknownWorkflowShape as e:
        return str(e)
    return views_change(b_view, h_view)


def build_bat_jobs(text: str) -> set:
    """The jobs of a workflow that build a package the test jobs install, or
    against one: those that call one of PACKAGE_WORKFLOWS (their with: is
    what they pass to the build). Read from the workflow, so a new build job
    needs no entry here."""
    return {job for job, lines in workflow_jobs(text).items()
            if PACKAGE_BUILD_JOB.search("\n".join(lines))}


def bat_build_change(git) -> Optional[str]:
    """Why a change to build-and-test.yml changes a package build, or None
    when the jobs that build one (build_bat_jobs of either side) and the
    lines outside the jobs, which they read too (the permissions the
    Windows builds take, the release input), are the same on both sides
    (jobs_view). A test job, changes, which decides what runs, and summary
    build nothing a test job installs. Fails closed as bat_hipep_change, and
    when no job of either side builds a package."""
    base = git.show("base", BUILD_AND_TEST) if git else None
    head = git.show("head", BUILD_AND_TEST) if git else None
    if base is None or head is None:
        return "the changed lines cannot be read"
    try:
        jobs = build_bat_jobs(base) | build_bat_jobs(head)
        if not jobs:
            return "no job builds a package"
        b_view, h_view = jobs_view(base, jobs), jobs_view(head, jobs)
    except UnknownWorkflowShape as e:
        return str(e)
    return views_change(b_view, h_view)


# The jobs of build-and-test.yml that run the product's NPU tests: those
# that need npu-gate (every job on the NPU and sweep runners must, so a new
# one needs no entry here) but summary, which reports on them, and the
# dev-kit bench, which only engine or kernel source runs (BENCH_CI); with
# npu-gate and npu-approve, which gate them. Read with them: the lines
# outside the jobs (the env they read, CI_MQ_LIVE and FLM_CASE_TIERS, the
# triggers and permissions) and the steps of changes that collect the test
# scripts they run (NPU_INPUT_STEPS). A change only elsewhere (changes,
# which decides what runs, summary, ci-checks, the dev-kit jobs, a comment)
# changes no NPU test (bat_npu_change).
NPU_GATE_JOBS = ("npu-gate", "npu-approve")
NPU_REPORT_JOBS = ("summary",)
NPU_BENCH_JOB = re.compile(r"^devkit-bench")
# The steps of other jobs the NPU test jobs take their test scripts from:
# changes' collection of the &test-scripts directories (the npu_test
# harness, the actions, the API tests), which the Linux test jobs check out
# and the Windows ones download, and its upload, the test-scripts artifact.
# test_changes.py checks that every anchor an NPU test job aliases is
# defined in one of those jobs or these steps, and every artifact one
# downloads by name is uploaded by one of them or a package build.
NPU_INPUT_STEPS = {"changes": ("Collect test scripts", "Upload test scripts")}
# A scalar alias (`key: *name`), which jobs_view resolves only as a step.
SCALAR_ALIAS = re.compile(r"^(\s*[A-Za-z0-9_-]+:[ \t]+)\*([A-Za-z0-9_-]+)([ \t]*(#.*)?)$")
STEP_NAME = re.compile(r"^      (?:- |  )(?:&[A-Za-z0-9_-]+[ \t]+)?name:[ \t]*(.+?)[ \t]*$")


def npu_bat_jobs(text: str) -> set:
    """The NPU test jobs of a workflow and their gates (see above); empty
    when no job needs npu-gate. UnknownWorkflowShape as workflow_jobs."""
    jobs = workflow_jobs(text)
    tests = {job for job, lines in jobs.items() if "npu-gate" in job_needs(lines)
             and job not in NPU_REPORT_JOBS and not NPU_BENCH_JOB.match(job)}
    return tests | (set(NPU_GATE_JOBS) & set(jobs)) if tests else set()


def step_lines(lines: list, name: str) -> Optional[list]:
    """The lines of the step whose `name:` is name in a job's lines (from
    its `- ` line to the next step's, or the end of the job), or None."""
    starts = [i for i, line in enumerate(lines) if line.startswith("      - ")]
    for n, i in enumerate(starts):
        step = lines[i:starts[n + 1] if n + 1 < len(starts) else len(lines)]
        if any((m := STEP_NAME.match(line)) and m.group(1) == name for line in step):
            return step
    return None


def npu_bat_view(text: str) -> dict:
    """build-and-test.yml as the NPU test jobs see it: jobs_view of
    npu_bat_jobs (None: the lines outside the jobs), and "job: step" for
    each of NPU_INPUT_STEPS, comment and blank lines left out. A scalar
    alias to an anchor defined in one of those jobs or steps stays as
    written, since the anchor's own lines are in the view. UnknownWorkflowShape
    as jobs_view, when no job needs npu-gate, and when a step of
    NPU_INPUT_STEPS is missing."""
    jobs = npu_bat_jobs(text)
    if not jobs:
        raise UnknownWorkflowShape("no job needs npu-gate")
    every = workflow_jobs(text)
    view: dict = {}
    anchored = "\n".join(line for job in jobs for line in every.get(job, []))
    for job, names in NPU_INPUT_STEPS.items():
        for name in names:
            lines = step_lines(every.get(job, []), name)
            if lines is None:
                raise UnknownWorkflowShape(f"job {job} has no step {name!r}")
            anchored += "\n" + "\n".join(lines)
            view[f"{job}: {name}"] = [l.rstrip() for l in lines if l.strip() and not l.strip().startswith("#")]
    defined = set(re.findall(r"&([A-Za-z0-9_-]+)", anchored))
    masked = "\n".join(SCALAR_ALIAS.sub(r"\1(alias \2)\3", line) if (m := SCALAR_ALIAS.match(line))
                       and m.group(2) in defined else line for line in text.splitlines())
    view.update(jobs_view(masked, jobs))
    return view


def bat_npu_change(git) -> Optional[str]:
    """Why a change to build-and-test.yml changes an NPU test, or None when
    its NPU view (npu_bat_view) is the same on both sides. Fails closed as
    bat_hipep_change."""
    base = git.show("base", BUILD_AND_TEST) if git else None
    head = git.show("head", BUILD_AND_TEST) if git else None
    if base is None or head is None:
        return "the changed lines cannot be read"
    try:
        b_view, h_view = npu_bat_view(base), npu_bat_view(head)
    except UnknownWorkflowShape as e:
        return str(e)
    return views_change(b_view, h_view)

# The dev-kit bench CI (devkit-bench.yml, devkit-bench-comment.yml, their
# actions, scripts and the scripts' tests). Build and Test calls
# devkit-bench.yml only for engine or kernel source, so a
# change to the bench CI alone selects nothing there: no product suite, no
# dev-kit area and no bench. Its unit tests still run in the ci-checks job;
# the rest is exercised by dispatching devkit-bench.yml on the branch
# against a Build and Test run. build-and-test.yml itself, which calls it,
# is DEVKIT_CI.
BENCH_CI = re.compile(
    r"^\.github/(workflows/devkit-bench(-comment)?\.yml$|actions/devkit-bench[^/]*/"
    r"|script/devkit-bench/|script/ci/test_devkit_bench[^/]*\.py$)")


# Files no job of a pull request's Build and Test run builds, packages or
# reads, beyond the ci-checks job's checks (the CI unit tests, their runner
# and what scopes them, check_internal_refs.py), which run on every event
# (the unit tests for every change but one of documentation alone or a
# verified swap commit's binaries, which these files never are), and the
# summary job's merge_reports.py, which runs on every run whatever
# changed (an NPU suite only feeds it reports; test_merge_reports.py tests
# it on reports the npu_test harness writes, so a harness change, which
# runs every suite, checks the contract both ways): a change made only of
# these (and documentation) builds and tests nothing, and they select no
# dev-kit area. Other workflows test them on the same pull request where
# they can: cpu-tests.yml builds and runs the src/test and src/tests
# programs it lists (oga_hipep through oga_hipep_tests.ps1),
# pr-security-scan.yml reads the scan configs, smolvla-package.yml tests
# itself. The rest run on
# a schedule or dispatch (build-container.yml, which
# builds the root Dockerfile into the image the Linux builds pull; the weekly
# scan; auto-label.yml, on new issues and pull requests; release.yml, which
# calls Build and Test, never the other way; signing-test.yml, which signs
# the latest release's files; linux-hipep-smoke.yml, manual Linux HIPEP smoke),
# or by hand (the engine test harnesses under src/test, the developer scripts).
# src/test is all of it but NPU_TEST_INPUTS, which a Build and Test job reads.
# Workflows, actions and script/ci files are also outside when they are not
# in build_and_test_closure, so a new standalone workflow and its script need
# no entry here; the workflows listed below are the fallback for a checkout
# where the closure cannot be worked out.
NPU_TEST_INPUTS = ("openai_api_test/", "openai_usage/", "d3_video/fixtures/",
                   "model_extension_gemma4e/", "model_extension_consumer/")
OUTSIDE_BUILD_AND_TEST = re.compile(
    r"^(Dockerfile$"
    r"|\.github/(dependabot\.yml|actionlint\.yaml)$"
    r"|\.github/scan_tools_configs/"
    r"|\.github/workflows/(smolvla-package|cpu-tests|pr-security-scan|weekly-security-scan|auto-label"
    r"|build-container|release|signing-test|ci-alert|mq-sweep|linux-hipep-smoke|test-models-comment)\.yml$"
    # ci_alert.py runs only in ci-alert.yml; build-and-test.yml names it in a
    # comment, which would put it in the closure (and every dev-kit area).
    r"|\.github/script/ci/(test_[^/]*\.py|check_internal_refs\.py|merge_reports\.py|oga_hipep_tests\.ps1"
    r"|ci_alert\.py|mq_sweep\.py)$"
    # ci-checks' runner of the CI unit tests, the class times it packs its
    # processes by and the scope that picks what it runs: as the tests they
    # run, read by that job alone.
    r"|\.github/script/ci/(run_unit_tests\.py|unit_test_seconds\.json|ci_checks_scope\.py)$"
    # The manifest selector in shadow (ci_select.py, its Windows hunk
    # detector, the manifest and the unit tests' fixtures): the changes job
    # runs it beside this file for its step summary, and only the NPU
    # scope (npu_scope.py) reads its Windows answer, which changes no
    # package and no NPU test of the run that changes the selector (the
    # scope's decider rule cuts nothing then), so a change to it runs the
    # CI unit tests alone. The cutover to the manifest takes these out
    # again.
    r"|\.github/script/ci/(ci_select|platform_hunks)\.py$"
    r"|\.github/script/ci/fixtures/"
    r"|\.github/ci/manifest\.yml$"
    # The carried verdict in shadow (Build and Test's carry-verdict job): it
    # runs main's copy, never the pull request's, and no job reads its
    # answer.
    r"|\.github/script/ci/carry_verdict\.py$"
    # The carried push and the nightly net (Build and Test's "Carried push",
    # "Nightly net" and summary's "Carried push"): no pull request's or merge
    # queue entry's run runs the script; a push to main runs main's copy
    # before the push, the nightly and summary main's own, and when it fails
    # every Windows job runs and the nightly runs as without it. The CI unit
    # tests test it.
    r"|\.github/script/ci/push_carry\.py$"
    # The HIPEP full-tier cadence (Build and Test's step of that name): no
    # pull request's or merge queue entry's run runs the script; the
    # nightly and a release run their own copy, and when it fails the STX
    # Halo runs its full tier and a release warns of nothing. The CI unit
    # tests test it.
    r"|\.github/script/ci/hipep_cadence\.py$"
    r"|\.github/script/npu_test/tools/(build_asr_eval|make_vision_assets)\.py$"
    # Read by the NPU tests only to report an owned failure as a warning: a
    # change to it changes no test (ci/test_known_failures.py checks it), and
    # the next run shows its effect.
    r"|\.github/script/npu_test/known_failures\.json$"
    # The suite time budgets: merge_reports.py, in the summary job of every
    # run, warns on them and never fails, and no test reads them, so a change
    # to them changes no test (test_merge_reports.py checks the file).
    r"|\.github/ci/budgets\.yml$"
    r"|\.github/script/npu_test/assets/(test_audio\.mp3|test_image2\.jpg)$"
    r"|\.github/script/assets/d3_goldens_flash\.jsonl$"
    r"|src/(home_install\.sh|update_qwen35\.sh|WinSetup\.ps1|CMakeSettings\.json)$"
    r"|src/inno/flm\.iss$"
    r"|src/tests/"
    r"|src/test/(?!(" + "|".join(re.escape(d) for d in NPU_TEST_INPUTS) + r"))"
    r"|\.github/workflows/(?:amd-skills-evals|package-skills)\.yml$"
    r"|skills/|\.github/script/skill-(?:test|package)/|\.gitattributes$)")

# Files that go into a package or an installer, or check a built package,
# but that no NPU or GPU test can observe: the packages build (so a broken
# one fails the run) and no NPU suite or HIPEP runs for them. The .deb and
# MSI installers (debian/, src/wix/, the src/inno files src/wix/get_files.bat
# copies) have install tests of their own, on the weekly run and a release
# when FLM_INSTALL_TESTS is set, and every MSI a run builds gets the hosted
# MSI smoke test (msi_smoke.py); the third-party notices ship beside the binary.
BUILD_ONLY = re.compile(
    r"^(debian/"
    r"|src/wix/"
    r"|src/inno/(get_files\.bat|logo\.ico)$"
    r"|THIRD_PARTY_NOTICES\.txt$"
    r"|\.github/actions/(win-msi|remove-package)/"
    r"|\.github/script/ci/(check_no_copyleft_libs\.sh|msi_smoke\.py)$)")

# What a .deb is built from beyond the source every package compiles: its
# packaging (debian/), the third-party notices it ships, the check it must pass,
# the Linux build that makes it, and the CMake files whose non-portable
# branches (the linux-default preset, if(NOT FLM_PORTABLE_BUILD) link and
# install rules) only the .deb configures. A pull request builds the Ubuntu
# 24.04 .debs only when one of these changed (deb); otherwise they compile
# the same code the portable packages do. Pushes and the nightly build them
# whatever changed, so a toolchain break shows on main the same day.
DEB_INPUTS = re.compile(
    r"^(debian/"
    r"|src/CMakeLists\.txt$"
    r"|src/CMakePresets\.json$"
    r"|src/cmake/"
    r"|THIRD_PARTY_NOTICES\.txt$"
    r"|\.github/script/ci/check_no_copyleft_libs\.sh$"
    r"|\.github/workflows/lin-build\.yml$"
    r"|\.github/actions/lin-build/)")

# What the MSI is made from beyond the binaries every Windows package ships:
# the WiX source, the src/inno files src/wix/get_files.bat copies, the
# third-party notices, the Windows build that packs it, the actions that build and
# remove it and the smoke test itself. A pull request smoke-tests its MSI on
# a hosted runner (msi-smoke) only when one of these changed (msi); pushes,
# the nightly, the weekly run, dispatches and a release always do.
MSI_INPUTS = re.compile(
    r"^(src/wix/"
    r"|src/inno/(get_files\.bat|logo\.ico)$"
    r"|THIRD_PARTY_NOTICES\.txt$"
    r"|\.github/workflows/win-build\.yml$"
    r"|\.github/actions/(win-build|win-msi|sign-msi|remove-package)/"
    r"|\.github/script/ci/(test_)?msi_smoke\.py$)")

# The API test modules whose every case (but the manual ones) the api suite
# runs on the pull request that changes them (api_modules): the module, or
# openai_usage for the usage script.
API_TEST_MODULE = re.compile(r"^src/test/(?:openai_api_test/(test_\w+)|(openai_usage)/test_usage_contract)\.py$")


def add_api_modules(d, files: list) -> None:
    """d.api_modules from the changed files (ci_select.py calls it too)."""
    d.api_modules = sorted({next(g for g in m.groups() if g)
                            for m in map(API_TEST_MODULE.match, files) if m})
    if d.api_modules:
        d.reasons.append(f"API test module(s) {', '.join(d.api_modules)} changed -> the api suite "
                         "runs every case of theirs but the manual ones")

# The dev-kit engines (flm-dev-kit/FLM_DLL/detail/<engine>) and what they
# serve: engine -> families, models, uses (the engines whose code it
# compiles), plus the shared detail/ units. It maps the dev kit's
# directories, and family_tables the product's src/ engine names from it
# (see BUILTIN_FRONTENDS below).
DEVKIT_DLL = "flm-dev-kit/FLM_DLL/"
DEVKIT_ENGINES = "flm-dev-kit/FLM_DLL/engines.json"
# FLM_DLL files that build into no engine library. They keep the dll area
# (devkit-engines still builds, and its lin-hrx job compiles and runs
# tests/), but select no engine family, so nothing is staged, benched or
# swapped for them (engine builds are not byte-reproducible: a rebuild for
# a file no engine compiles would only churn the committed binaries):
#   - the per-model dev helpers (CI runs build.sh and build_manylinux.sh) and
#     the model registries
#   - common/: no Makefile, CMakeLists.txt or build script reads it
#     (COMMON_LIB_DIR in the Makefiles is an unused build-output path)
#   - tests/: compiled and run on its own by devkit-build-lib-lin (HRX), never
#     into an engine
#   - an engine's tools/ and host_ref/ and qwen3_asr_npu's audio/test/ and
#     decoder test programs: own main()s behind opt-in make targets, never in
#     an engine's "all" or its CMakeLists.txt (whose globs do not reach
#     subdirectories). An allowlist of file types: a header (or a
#     CMakeLists.txt) there still counts, as a quoted #include reaches it.
#     qwen3_5_omni globs recursively (CMakeLists.txt GLOB_RECURSE), so its
#     subdirectories all count. test_changes.py DevKitNoStageGuards fails
#     when a build or an #include starts reading any of these
DEVKIT_DLL_NO_BUILD = re.compile(
    r"^flm-dev-kit/FLM_DLL/(build_(?!manylinux\.sh$)[A-Za-z0-9_]+\.sh|model_list[^/]*\.json"
    r"|(.*/)?\.gitattributes|common/.+|tests/.+)$"
    r"|^flm-dev-kit/FLM_DLL/detail/(?!qwen3_5_omni/)[^/]+/(tools|host_ref)/(.*/)?"
    r"((?!(?i:CMakeLists\.txt)$)[^/]+\.(?i:cpp|cc|cxx|py|sh|json|md|txt)|Makefile|\.gitignore)$"
    r"|^flm-dev-kit/FLM_DLL/detail/qwen3_asr_npu/(audio/test/([^/]+\.(?i:cpp|cc|cxx|py|sh|json|md)"
    r"|Makefile|\.gitignore)|decoder/(test_[^/]*\.cpp|Makefile))$")

# FLM_Xclbin files that "make bitstream" (what devkit-xclbins runs) never
# reads: a unit's host program sources (host/, built only by "make host",
# which CI never runs) and its route viewer (visualize.py, "make viz"). They
# select no dev-kit area and are no kernel source, so no kernel is rebuilt,
# staged or swapped for them (devkit_xclbin_plan.py maps them to no unit);
# devkit-static still runs (devkit_catalog) for the copyright-notice check of
# an added file. Only C/C++ sources: host.mk is parsed by make bitstream and
# -includes host/*.d. minicpm_ocr/vision_overlay/, MiniCPM_V_Q80/vision_overlay/,
# MiniCPM_V_Q80/vision_overlay2/ and MiniCPM_V_Q80/prefill_overlay/ are left out: their bitstream recipes write and
# compare host/op_configs.hpp and host/overlay_layout.hpp. So is Bonsai/prefill_overlay/ (its check_engine).
# The regex is the shape; xclbin_no_bitstream() also requires host/ or
# visualize.py to sit directly in the deepest build unit (build_units.json)
# holding the file, so a unit named host, or a host/ inside a unit's kernel
# tree, still counts as kernel source.
XCLBIN = "flm-dev-kit/FLM_Xclbin/"
BUILD_UNITS = f"{XCLBIN}build_units.json"
# The dev-kit build output (artifact) each model's kernel slot holds
# (kernel_loads, slot_outputs: kernel_models).
KERNEL_ASSIGNMENT = f"{XCLBIN}kernel_assignment.json"
XCLBIN_NO_BITSTREAM = re.compile(
    r"^flm-dev-kit/FLM_Xclbin/(?!minicpm_ocr/vision_overlay/|MiniCPM_V_Q80/vision_overlay2?/|MiniCPM_V_Q80/prefill_overlay/|Bonsai/prefill_overlay/)(?:[^/]+/)+"
    r"(?:host/(?:[^/]+/)*[^/]+\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx|inl)|visualize\.py)$")


def load_build_units(repo: Path) -> Optional[frozenset]:
    """The build unit names of build_units.json in repo; None when unreadable."""
    try:
        units = json.loads((repo / BUILD_UNITS).read_text(encoding="utf-8"))["units"]
        return frozenset(u for u in units if isinstance(u, str))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def xclbin_no_bitstream(path: str, units: Optional[Iterable[str]]) -> bool:
    """Whether path is a kernel host program source or route viewer no
    bitstream build reads: XCLBIN_NO_BITSTREAM's shape, and host/ or
    visualize.py directly in the deepest build unit holding it. Unknown
    units (None): False, so the file counts as kernel source."""
    if units is None or not XCLBIN_NO_BITSTREAM.match(path):
        return False
    rel = path[len(XCLBIN):]
    unit = max((u for u in units if rel.startswith(u + "/")), key=len, default=None)
    if unit is None:
        return False
    rest = rel[len(unit) + 1:]
    return rest.startswith("host/") or rest == "visualize.py"

# Kernels only a model outside the NPU catalog loads (kernel_assignment.json
# smolvla:500m, engines.json served_elsewhere: FLM_Pybind/SmolVLA).
# devkit_stage.py never stages them, so they select the xclbin area (the
# devkit-xclbins compile and RTP checks) but are no source to stage: no
# devkit_stage, so no product build or npu-approve waits for nothing, and no
# bench. test_changes.py checks no catalog model is assigned one.
DEVKIT_XCLBIN_UNSTAGED = re.compile(r"^flm-dev-kit/FLM_Xclbin/SMOLVLA/")

# What the dev-kit perf and accuracy benches (devkit-bench.yml) measure: the
# dev-kit engine and kernel sources and what builds them. Under these
# prefixes every file counts but documentation (NON_CODE), the FLM_DLL files
# that build no engine (DEVKIT_DLL_NO_BUILD), the kernel host programs and
# route viewers (xclbin_no_bitstream), SmolVLA's kernels
# (DEVKIT_XCLBIN_UNSTAGED) and BENCH_NOT_SOURCE.
DEVKIT_BENCH_SOURCE = re.compile(r"^flm-dev-kit/(FLM_DLL|FLM_Xclbin)/")
# Figures, rendered pages and licence copies beside the sources: no build
# reads them.
BENCH_NOT_SOURCE = re.compile(r"\.(png|jpe?g|gif|svg|pdf|html?)$|(^|/)LICENSE[^/]*$", re.IGNORECASE)


def is_bench_source(path: str, units: Optional[Iterable[str]] = None) -> bool:
    """Whether a changed file is dev-kit engine or kernel source (devkit_bench,
    which also needs Build and Test to build something to bench). The kernel
    build image's files (DEVKIT_ONLY, toolchain.lock included) are not:
    devkit-aie-image.yml tests them, and Build and Test builds nothing for
    them. Nor are the files DEVKIT_BENCH_SOURCE's comment lists; units are
    the build units (load_build_units) xclbin_no_bitstream needs, None:
    a host program counts as source."""
    return bool(DEVKIT_BENCH_SOURCE.match(path)) and devkit_only_areas(path) is None and not (
        is_non_code(path) or DEVKIT_DLL_NO_BUILD.match(path) or BENCH_NOT_SOURCE.search(path)
        or xclbin_no_bitstream(path, units) or DEVKIT_XCLBIN_UNSTAGED.match(path))


class ConfigError(ValueError):
    """A dev-kit map the selection needs is incomplete (an include/models
    directory no engine owns): the changes job fails with it."""


@dataclass
class DevkitEngines:
    """flm-dev-kit/FLM_DLL/engines.json, parsed."""
    engines: dict  # engine -> {"families": [...], "models": [...], "uses": [...]}
    shared: frozenset

    @classmethod
    def parse(cls, text: Optional[str]) -> Optional["DevkitEngines"]:
        try:
            data = json.loads(text) if text else None
        except ValueError:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("engines"), dict):
            return None

        def str_list(v) -> bool:
            return isinstance(v, list) and all(isinstance(x, str) for x in v)

        # A malformed entry (devkit_check reports it) makes the whole file
        # unreadable, so callers fall back to every family rather than test
        # a wrong set (a string "families" would split into characters).
        fields = ("families", "models", "uses")
        if not all(isinstance(v, dict) and all(str_list(v.get(f, [])) for f in fields)
                   for v in data["engines"].values()):
            return None
        shared = data.get("shared", [])
        if not str_list(shared):
            return None
        engines = {k: {f: list(v.get(f, [])) for f in fields} for k, v in data["engines"].items()}
        return cls(engines, frozenset(shared))

    def families(self, engine: str) -> set:
        return set(self.engines.get(engine, {}).get("families") or [])

    def all_families(self) -> set:
        return {f for e in self.engines for f in self.families(e)}

    def serving(self, families: set) -> set:
        """The engines serving one of these families: what devkit-stage
        stages for them (devkit_overlay.units_to_overlay, below every
        family)."""
        return {e for e in self.engines if self.families(e) & families}

    def running_families(self, model: str, family: str) -> set:
        """The families of the engines that may run a catalog model: the one
        whose "models" list it (devkit_check.py: one at most), and those
        serving its family, the one builtin_backends.cpp registers for it
        among them (test_changes.py
        test_every_engine_registration_is_one_of_its_families): what
        kernel_loads reads DRAFT_ONLY_SLOTS and UNDRAFTED_SLOTS by."""
        return {f for e, entry in self.engines.items()
                if model in (entry.get("models") or []) or family in (entry.get("families") or [])
                for f in self.families(e)}

    def with_users(self, engines: set) -> set:
        """These engines and every engine that uses one of them, transitively."""
        out, todo = set(), list(engines)
        while todo:
            e = todo.pop()
            if e in out:
                continue
            out.add(e)
            todo += [u for u, entry in self.engines.items() if e in (entry.get("uses") or [])]
        return out

    def header_owner(self, name: str) -> Optional[str]:
        """include/models/<name> pairs with detail/<name> or detail/<name>_npu."""
        return next((c for c in (name, f"{name}_npu") if c in self.engines), None)

    def engines_of(self, path: str) -> Optional[set]:
        """The engines a flm-dev-kit/FLM_DLL path builds into, before adding
        their users: a set, or None for every engine. Call only for paths
        under FLM_DLL that are not DEVKIT_DLL_NO_BUILD."""
        parts = path[len(DEVKIT_DLL):].split("/")
        if parts[0] == "detail" and len(parts) >= 3:
            if parts[1] in self.engines:
                return {parts[1]}
            return None  # a shared unit, or a directory engines.json does not know
        if parts[:2] == ["include", "models"] and len(parts) >= 4:
            owner = self.header_owner(parts[2])
            return {owner} if owner else None
        return None


def devkit_area(path: str) -> Optional[str]:
    """The dev-kit area of a path under flm-dev-kit/, None outside all areas."""
    return next((area for area, prefix in DEVKIT_AREAS if path.startswith(prefix)), None)


def devkit_only_areas(path: str) -> Optional[set]:
    """The dev-kit areas of a kernel build image path (DEVKIT_ONLY), possibly
    none; None for any other path."""
    return next((set(areas) for rx, areas in DEVKIT_ONLY if rx.match(path)), None)


def devkit_extra_areas(path: str) -> set:
    """The areas besides its own that a dev-kit path selects (DEVKIT_ALSO)."""
    out: set = set()
    for rx, areas in DEVKIT_ALSO:
        if rx.match(path):
            out |= areas
    return out


# Engine and frontend -> the catalog families they serve, derived from the
# files a new model edits anyway (family_tables), so a new engine, frontend
# or family needs no row here:
#   engines    flm-dev-kit/FLM_DLL/engines.json: engine <name>[_npu] -> its
#              families, what a change to the engine tests.
#   frontends  src/common/AutoModel/builtin_frontends.cpp, Register<Class>(
#              registry, "family"), and the modeling_<name>.hpp headers it
#              includes: a header -> the families of the classes it declares
#              and of every class derived from one of them (modeling_gemma4e
#              reaches gemma4-moe: Gemma4_Moe derives from Gemma4e). A
#              frontend serves only the families registered for it:
#              modeling_lfm3 serves lfm3 and lfm3-dspark, not d1, which the
#              lfm3 engine library also serves (d1 loads through
#              AutoDecisionModel/d1_decision_model.cpp and d1_npu).
# Both keep only the families the head catalog (src/model_list.json) lists:
# qwen3.5-omni is registered but has no catalog entry, so its frontend
# belongs to no family. An engine's name appears in several spellings across
# the tree; engine_families looks each up with "_npu" and a "lib" prefix
# stripped:
#   src/lib/{xrt,hrx}/[lib]<name>_npu.{so,dll,lib}  prebuilt engine libraries
#   src/include/models/<name>/flm/**              their headers
#   src/include/AutoModel/modeling_<name>.hpp     frontends (and the .cpp
#   src/common/AutoModel/modeling_<name>[_image|_audio].cpp  beside them),
#                                                 else the engine of the name
#   src/test/<name>[_npu]/**                      engine unit tests
# What those files cannot tell is in ENGINE_NAMES and FRONTEND_SOURCES.
BUILTIN_FRONTENDS = "src/common/AutoModel/builtin_frontends.cpp"
FRONTEND_HEADER = "src/include/AutoModel/modeling_{}.hpp"

# Engine directory names (include/models/<name>, src/test/<name>[_npu]) that
# no engines.json engine has, and the families they serve.
ENGINE_NAMES = {
    # The qwen4 corelib backend's headers (include/models/qwen4/core; qwen4
    # has no CORE_FAMILIES row): the qwen4_moe engine's families.
    "qwen4": ("qwen4", "qwen4-dflash2"),
    # d1's engine interface (include/models/d1/flm/aie2p/d1_npu.hpp), which
    # the lfm3 engine library implements for d1 alone (devkit_bench_select.py
    # HEADERS).
    "d1": ("d1",),
}

# Frontend sources with no header of their own -> the classes they
# implement: modeling_gemma4e_dflash.cpp implements Gemma4e_DFlash and
# Gemma4e_DFlash_Flash, and both run its _speculative_loop;
# modeling_qwen3_asr_stream.cpp is Qwen3_ASR's streaming transcription.
FRONTEND_SOURCES = {
    "gemma4e_dflash": ("Gemma4e_DFlash", "Gemma4e_DFlash_Flash"),
    "qwen3_asr_stream": ("Qwen3_ASR",),
}

# The tables as written by hand before family_tables derived them: ENGINES
# and FRONTEND_FAMILIES (below). Kept while pull requests that add rows to
# them are open (#1513, #1529, #1531, #1533): with_written_rows unions each
# row with what family_tables derives, so a row can widen a lookup, never
# narrow it. Add no row; test_changes.py keeps a copy of both as they stood
# and checks the derivation alone still gives every row. Remove both, and
# with_written_rows, once those have landed; then the tests that still name
# the qwen3_asr engine's families ({"r2t2"}: #1531 edits those lines) can
# read them from engines.json, as the other engine tests do.
ENGINES = {
    # names                                  families
    ("llama", "llama3"):                     ("llama3", "deepseek-r1"),
    ("qwen3",):                              ("qwen3", "qwen3-it", "qwen3-tk", "deepseek-r1-0528"),
    # A copy of the qwen3 engine with the K1 prefill (Q4_1 block-float gemm).
    ("qwen3_rerank",):                       ("qwen3-reranker",),
    ("qwen2",):                              ("qwen2",),
    ("qwen2vl",):                            ("qwen2vl",),
    # Qwen3VL_Flash derives from Qwen3VL and its engine includes qwen3vl_npu.
    ("qwen3vl",):                            ("qwen3vl", "qwen3vl-flash"),
    ("qwen3vl_flash",):                      ("qwen3vl-flash",),
    # qwen3.5-dflash2 is the same engine and frontend with a draft package.
    ("qwen3_5vl",):                          ("qwen3.5", "qwen3.5-dflash2"),
    ("minicpm_v_4_7", "minicpm_v"):          ("minicpm-v-4.7",),
    ("minicpm_v_4_7_moe", "minicpm_v_moe"): ("minicpm-v-4.7-moe",),
    ("minicpm_v_4_7_bf16", "minicpm_v_bf16"): ("minicpm-v-4.7-bf16",),
    ("minicpm_v_4_7_q80", "minicpm_v_q80"):   ("minicpm-v-4.7-q80",),
    ("minicpm_ocr",):                        ("minicpm-ocr",),
    ("minicpm5_moe", "minicpm5"):            ("minicpm5",),
    ("flint",):                              ("flint1.1",),
    # qwen4-dflash2 is the same engine and frontend with a draft package.
    ("qwen4_moe", "qwen4"):                  ("qwen4", "qwen4-dflash2"),
    ("qwen3_6_moe",):                        ("qwen3.6-moe",),
    # qwen3.8-dflash2 is the same engine with a draft package (Qwen3_8DFlash2 derives from Qwen3_8MTP).
    ("qwen3_8mtp", "qwen3_8_mtp"):           ("qwen3.8-mtp", "qwen3.8-dflash2"),
    ("gemma", "gemma3"):                     ("gemma3",),
    ("gemma_text", "gemma3_text"):           ("gemma3-text",),
    # Gemma4e_Flash, Gemma4e_DFlash and Gemma4e_DFlash_Flash derive from Gemma4e and their engines include gemma4e_npu.
    ("gemma4e",):                            ("gemma4e", "gemma4e-flash", "gemma4e-dflash", "gemma4e-dflash-flash"),
    ("gemma4e_flash",):                      ("gemma4e-flash",),
    ("gemma4e_dflash",):                     ("gemma4e-dflash",),
    ("gemma4e_dflash_flash",):               ("gemma4e-dflash-flash",),
    ("gemma4_12b",):                         ("gemma4-12b",),
    ("gemma4_moe",):                         ("gemma4-moe",),
    ("hunyuan",):                            ("hunyuan",),
    ("hy_mem", "hy_memory"):                 ("hy-memory",),
    # inkling-2-dflash2 is the same engine and frontend with a draft package.
    ("inkling2",):                           ("inkling-2", "inkling-2-dflash2"),
    ("gpt_oss",):                            ("gpt-oss",),
    ("lfm2",):                               ("lfm2", "lfm2.5-tk"),
    # d1 (LiquidAI d1-Omni, d1-2B, d1-3B) runs its one-pass decision backbones on the lfm3 engine.
    ("lfm3",):                               ("lfm3", "lfm3-dspark", "d1"),
    ("d1",):                                 ("d1",),
    # d1o: d1-omni:600m's own engine (FLM_DLL/detail/d1o_npu).
    ("d1o",):                                ("d1",),
    ("nanbeige",):                           ("nanbeige",),
    # Bonsai-8B (1-bit Qwen3-8B): its own engine and frontend.
    ("bonsai",):                             ("bonsai",),
    # A copy of the qwen3 engine with the QKV bias, Q8_0 weights and 4 KV heads.
    ("sweep_next_edit",):                    ("sweep-next-edit",),
    ("phi4",):                               ("phi4",),
    ("gemma_embedding",):                    ("embed-gemma",),
    ("embedding_gemma2",):                   ("embed-gemma2",),
    ("bert_embedding",):                     ("bert-embed",),
    ("d3",):                                 ("d3",),
    ("whisper",):                            ("whisper-v3", "whisper"),
    # r2t2 (Confucius4-R2T2) and qwen3-asr (Qwen3-ASR-1.7B) run on the qwen3_asr
    # engine; qwen3_asr_stream is r2t2's streaming frontend.
    ("qwen3_asr", "qwen3_asr_stream"):       ("r2t2", "qwen3-asr"),
    # Cohere Transcribe 2: its engine and its server frontend (src/common/cohere_asr).
    ("cohere_asr",):                         ("cohere-transcribe2",),
    # Parakeet-TDT: its engine and its server frontend (src/common/parakeet_tdt).
    ("parakeet_tdt",):                       ("parakeet-tdt-v2", "parakeet-tdt-v3"),
    # Qwen3-TTS: its engine and its server frontend (src/common/qwen3_tts).
    ("qwen3_tts",):                          ("qwen3-tts",),
    # A frontend with no engine library: its families run on oga-hipep alone.
    ("template_chat",):                      ("laguna", "nemotron-h", "step3.5"),
    # Built but registered for no catalog family.
    ("qwen3_5_omni",):                       (),
}

# The corelib backends (src/common/models/<name>/core, src/include/models/
# <name>/core, src/test/<name>_core) serve only the family they register for
# in builtin_backends.cpp, not every family of the flm engine of that name.
CORE_FAMILIES = {
    "gemma4": ("gemma4e",),
    "phi4": ("phi4",),
    "qwen3": ("qwen3",),
    "qwen35": ("qwen3.5",),
    "qwen36": ("qwen3.6-moe",),
}

# The hand-written frontend rows whose families were not those of the
# engine of their name, kept with ENGINES (see there).
FRONTEND_FAMILIES = {
    "gemma4e": ("gemma4e", "gemma4e-flash", "gemma4e-dflash", "gemma4e-dflash-flash", "gemma4-moe"),
    "gemma4e_dflash": ("gemma4e-dflash", "gemma4e-dflash-flash"),
    "qwen3_reranker": ("qwen3-reranker",),
    "lfm3": ("lfm3", "lfm3-dspark"),
}

# A family's frontend (src/{common,include}/AutoModel/modeling_<name>.{cpp,hpp}
# and its _image and _audio parts, which engine_families maps) is the code
# every model of its families runs through: the chat template, the prompt,
# images and audio, the generation loop (frontend_families). So is its
# engine (its headers, its prebuilt library and tests, a core backend), a
# SUBSYSTEMS entry's code and a model's backend registration or engine link
# line (model_wiring): code_families. What differs between those models
# (their weights, shapes and quantization) is in their catalog entries, so
# a change there, or a new model, tests every model of the family
# (families), and in their kernels, so a change to those tests a model that
# loads them (kernel_models). A pull request or a merge queue entry that
# reaches a family only through its code tests one model of it
# (one_model_families): the others would run the same code over other
# weights. That code can still branch on its model (a size, a draft
# package, a shape the engine tiles another way): the nightly tests every
# model, and a push to main that runs its NPU tests every model of those
# families; they are the net for that, bar TWO_DRAFTER_FAMILIES, which a
# pull request and a merge queue entry test in full.
FRONTEND = re.compile(r"^src/(include|common)/AutoModel/modeling_\w+\.(hpp|cpp)$")

# The draft families whose one frontend serves two kinds of drafter:
# Gemma4e_DFlash and Gemma4e_DFlash_Flash (modeling_gemma4e_dflash.cpp) load
# an MTP assistant when the draft package holds mtp_weight.q4nx
# (load_mtp_assistant) and a DFlash draft otherwise (load_draft), and
# _speculative_loop runs with whichever loaded. Each family has models of both kinds (gemma4-mtp:e4b and
# nemotron3.5-bolt-dflash:e4b), so its one smallest model would leave the
# other drafter untested until the nightly: a change to their frontend,
# their engine or the kernels they load tests every model of them
# (families), on a pull request and a merge queue entry too. npu_test
# plan.py's API_EVERY_TOUCHED_MODEL holds the same families, for the same
# reason; test_plan.py checks the two agree and that every family of the
# catalog whose drafts come in two kinds is one of them.
TWO_DRAFTER_FAMILIES = frozenset({"gemma4e-dflash", "gemma4e-dflash-flash"})

# Subsystems outside the per-engine layout, each serving one family.
SUBSYSTEMS = (
    ("whisper engine", r"src/(common|include)/whisper/", ("whisper-v3", "whisper")),
    ("cohere_asr frontend", r"src/(common|include)/cohere_asr/", ("cohere-transcribe2",)),
    ("parakeet_tdt frontend", r"src/(common|include)/parakeet_tdt/", ("parakeet-tdt-v2", "parakeet-tdt-v3")),
    ("qwen3_tts frontend", r"src/(common|include)/qwen3_tts/", ("qwen3-tts",)),
    # each embedding frontend serves its own family (first match wins: before the shared embedding code)
    ("embed-gemma frontend", r"src/(common|include)/AutoEmbeddingModel/modeling_gemma_embedding\.", ("embed-gemma",)),
    ("embed-gemma2 frontend", r"src/(common|include)/AutoEmbeddingModel/modeling_embedding_gemma2\.",
     ("embed-gemma2",)),
    ("bert-embed frontend", r"src/(common|include)/AutoEmbeddingModel/modeling_bert_embedding\.",
     ("bert-embed",)),
    ("embedding engine", r"src/(common|include)/AutoEmbeddingModel/|src/include/embedding_model\.hpp$",
     ("embed-gemma", "embed-gemma2", "bert-embed")),
    # d1's own contracts and models, d1o (d1-omni:600m) included (first match wins: before the shared decision code)
    ("d1 decision engine", r"src/(common|include)/(decision|AutoDecisionModel)/d1o?_"
     r"|src/include/models/d1/|src/test/d1_contract/", ("d1",)),
    ("decision engine", r"src/(common|include)/(decision|AutoDecisionModel)/"
     r"|src/include/decision_model\.hpp$", ("d3", "d1")),
    ("d3 video fixtures", r"src/test/d3_video/fixtures/", ("d3",)),
    # src/detail builds the gemma4e engine from source; gemma4e_flash
    # includes it.
    ("gemma4e engine source", r"src/detail/", ("gemma4e", "gemma4e-flash")),
    # An oga-hipep header that the qwen3.5 and minicpm-v-4.7 frontends include in every package.
    ("header the qwen3.5 and minicpm-v-4.7 frontends include", r"src/include/oga/oga_vision\.hpp$",
     ("qwen3.5", "minicpm-v-4.7")),
    # /v1/rerank dispatches to Qwen3_Reranker alone; with no family it ran the
    # rerank suite on nothing (its pr list is empty).
    ("rerank endpoint", r"src/server/rerank_handler\.cpp$", ("qwen3-reranker",)),
    # /v1/audio/speech dispatches to Qwen3TTS alone.
    ("speech endpoint", r"src/server/speech_handler\.cpp$", ("qwen3-tts",)),
)

# The oga-hipep backend, in the Windows XRT package only, runs on the GPU the
# catalog entries whose effective backend is oga-hipep: their "backend" key,
# or without one, a name ending in GPU_SUFFIX (model_list::backend_for_family).
# No NPU model runs its code (bar the header above) or those entries, so they
# name no family and run no NPU job: Test Windows HIPEP tests them, on every
# GPU entry. Its machine matrix (hipep-machines.json, hipep_machines.py) only
# shapes that job.
GPU_ONLY = re.compile(r"^(src/(common|include)/oga/"
                      r"|\.github/(hipep-machines\.json|script/ci/hipep_machines\.py)$)")
# The backend's own code, not the machine matrix (GPU_ONLY's other files).
GPU_BACKEND_CODE = re.compile(r"^src/(common|include)/oga/")
GPU_SUFFIX = "-oga-hipep"
# An entry's "backend" key (flm::backend::kBackendKey), when present, overrides
# the suffix rule; GPU_BACKEND is the oga-hipep backend's id.
GPU_BACKEND_KEY = "backend"
GPU_BACKEND = "oga-hipep"
# A family's frontend also drives its GPU entries, and its NPU engine does not:
# a change to the frontend of a family with one (gpu_families) reaches them.
GPU_FRONTEND = re.compile(r"^src/(include|common)/AutoModel/")
# The suites Test Windows HIPEP runs.
GPU_SUITES = {"chat", "api", "shutdown"}
# Those that test no NPU model, so a change to their tests runs no NPU job.
GPU_ONLY_SUITES = {"shutdown"}
# Shared code and CI on the oga-hipep path besides the backend (GPU_ONLY) and
# the frontends (GPU_FRONTEND): Test Windows HIPEP installs the Windows XRT
# package (win-build) with the pull request's npu_test harness and sends its
# requests through the server, which reads their images, templates the chat
# and hands it to the backend through the AutoModel dispatch; the command
# line (src/src, src/runner) starts it and flm pull (src/pull) downloads its
# weights. A change to any of these, or to a src/include header they include
# directly (the response filters, the prompt caches, routing, JSON, the
# corelib and device-load interfaces), runs it, whatever the NPU suites;
# test_changes checks that every such header is here or named as off the GPU
# path. So does a change to the job itself, its actions and the build of the
# package it installs; build-and-test.yml only when the jobs on that path
# change (bat_hipep_change). Other shared code (the NPU runtime and engines'
# libraries and headers, audio, video, the decision and embedding models,
# the Linux builds, the dev kit, the CI that only selects tests, which its
# unit tests cover) does not reach the GPU, so it runs no HIPEP. On a pull
# request a new model's wiring in the AutoModel registries and
# src/CMakeLists.txt reaches it only for a family with an oga-hipep entry
# (model_wiring).
#
# On a pull request, a merge queue entry and a push to main the job is a
# smoke test (hipep_smoke): its suites (chat, api, shutdown) on one small
# model, HIPEP_SMOKE_MODEL, plus the smallest oga-hipep model of each family
# the change reaches on the GPU path (hipep_families: a GPU family's
# frontend, an oga-hipep file that names it, its catalog entries) and the
# models it gives new weights (hipep_models). MiniCPM-V 4.7 1B (3.2 GB,
# cached on the npu-runners) has tools, reasoning, the thinking switch and
# pictures, so it reaches the oga branches of the shared code (the server's,
# builtin_backends' chat batch); standing in for shared code it runs its
# core cases alone (hipep_core_only), about 3 min, but every case for the
# backend's own code (GPU_BACKEND_CODE) and its suites' tests
# (gpu_suite_test). Of two smallest models of a family the one with more
# features is the pick (gpu_features). The whole GPU panel
# (npu_test plan.py PR_GPU) is the nightly's, the full tier the nightly's on
# the STX Halo's cadence (every 7 days, and the night after a change to the
# oga-hipep backend, to an entry only the Halo holds, or that the Halo would
# test here: build-and-test.yml's "HIPEP full-tier cadence" decides the
# changes since its last full run as a push), and a change whose reach is
# not known file by file still runs the panel (files unknown or none, as a
# release's tag; a catalog that cannot be compared or whose fields every
# entry reads: hipep_full): a fault that shows on one large model only is
# found there, within a week.
HIPEP_SMOKE_MODEL = "minicpm-v-4.7-oga-hipep:1b"
HIPEP_SHARED = re.compile(
    r"^(src/server/"
    r"|src/src/"
    r"|src/runner/"
    r"|src/pull/"
    r"|src/(common|include)/AutoModel/(?!modeling_)"
    r"|src/(common|include)/(chat|tokenizer|image)/"
    r"|src/include/(minja|onnxruntime-genai|utils)/"
    r"|src/include/(causal_lm|model_list|program_args|base64|model_residency|dual_serve|build_features"
    r"|wstream_buf|harmony_filter|inkling_filter|muse_filter|prompt_cache|prefix_slot_cache|update|device_load)\.hpp$"
    r"|src/include/(route|nlohmann|core)/"
    r"|src/common/utils\.cpp$"
    r"|src/(CMakeLists\.txt|CMakePresets\.json)$"
    r"|src/lib/[^/]+$"  # the Windows DLLs every package ships
    r"|third_party/"
    r"|\.github/workflows/win-build\.yml$"
    r"|\.github/actions/(win-build|install-package|npu-test)/"
    r"|\.github/script/npu_test/(?!suites/|assets/|tools/)"
    r"|\.github/script/ci/setup_windows_deps\.ps1$"
    r"|\.github/windows-deps/)")

# The extension bundle's own sources, its manifest schema and its CMake
# package files: Test Windows HIPEP never builds or loads the bundle, so they
# run chat (and the extension jobs) without HIPEP.
EXTENSION_TESTS = re.compile(r"^src/(test/model_extension_(gemma4e|consumer)/|schemas/"
                             r"|cmake/FastFlowLMModelExtension)")

# What the models-from-source and model-extension jobs (build-*-source,
# build-*-extension-*, test-*-source, test-*-extension-*) build or load that
# the prebuilt-engine packages do not: the Source variants compile the
# Gemma4e engine from src/detail (FLM_BUILD_GEMMA4E, src/detail/CMakeLists.txt)
# into an otherwise ordinary package, and model-extension-build.yml compiles
# src/detail again, with src/test/model_extension_gemma4e, into the
# Gemma4-open bundle, against the package's model-extension interface (the
# only package code it links: AutoModel/model_extension.h through
# FastFlowLM::ModelExtension) and src/lib's q4_npu_eXpress, mha and aiebu,
# with the tokenizers and the codecs from third_party/ and src/cmake/, and
# compiles in the shared chat, image and audio sources its CMakeLists.txt
# names (source_build_headers finds those and every header the engine and
# the bundle include). The package then loads it through its model-extension
# frontend and backend, fed by model_frontend's loader (manifest, paths,
# catalog overlay) and the --model-extension option (main.cpp, program_args,
# vm_args); the npu-test action passes that option, win-msi places the SDK
# the Windows bundle builds against, and build-and-test.yml wires the jobs
# (conditions, needs, artifact names) from detect-changes' source output:
# it counts only when a job on their path changed (bat_source_change).
# detect-changes, which computes that output (its tier step, whose unit test
# runs it for every event), builds and loads none of it, as this file does
# not. The server, the runtime and every other engine are the same in these
# packages as in the ones the other test jobs test, so a change to them
# leaves these jobs out; so does a change to the npu_test harness, which
# those jobs run too, and on a pull request a new engine library in
# src/CMakeLists.txt's link list, unless it is one these jobs build or one
# that compiles the code of one they build (model_wiring,
# source_build_reach). Of the jobs this selects, the two models-from-source
# test jobs run on a pull request, a merge queue entry and a push to main
# only for the source build's own files among these: the NPU scope
# (npu_scope.py source_tests, CI_SOURCE_TESTS) skips them when every one
# the change touches is an input every package shares (its SOURCE_SHARED:
# the top-level CMake files but for lines naming the source build, the
# command line, the codecs' CMake files, third_party, the build and test CI
# and the Windows dependencies); the builds and the extension jobs keep
# this rule.
SOURCE_BUILD = re.compile(
    r"^(src/detail/"
    r"|src/test/model_extension_(gemma4e|consumer)/"
    r"|src/schemas/"
    r"|src/cmake/(FastFlowLMModelExtension[^/]*|FlmAudioCodecs\.cmake|FlmImageCodecs\.cmake)$"
    r"|src/(CMakeLists\.txt|CMakePresets\.json)$"
    r"|src/include/models/gemma4e/"
    r"|src/(include|common)/AutoModel/(modeling_gemma4e(_image|_audio)?\.(hpp|cpp)|model_extension[^/]*"
    r"|model_frontend\.(hpp|cpp)|model_catalog_overlay\.hpp)$"
    r"|src/common/AutoEmbeddingModel/model_extension[^/]*$"
    r"|src/src/main\.cpp$"
    r"|src/include/(program_args|utils/vm_args)\.hpp$"
    r"|src/lib/(xrt|hrx)/(lib)?(q4_npu_eXpress|mha|aiebu|aiebu_static)\.(so|dll|lib|a)$"
    r"|third_party/"
    r"|\.github/workflows/(lin-build|win-build|model-extension-build)\.yml$"
    r"|\.github/actions/(lin-build|win-build|win-msi|npu-test)/"
    r"|\.github/script/ci/setup_windows_deps\.ps1$"
    r"|\.github/windows-deps/)")
# The sources whose quoted #includes source_build_headers follows, and the
# include directories they are compiled with (src/detail/CMakeLists.txt,
# src/test/model_extension_gemma4e/CMakeLists.txt).
SOURCE_BUILD_ROOTS = ("src/detail", "src/test/model_extension_gemma4e")
SOURCE_BUILD_INCLUDE_DIRS = ("src/include", "src/detail")
QUOTED_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.MULTILINE)
C_SOURCE = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl", ".inc")
# The CMake files that name single sources outside SOURCE_BUILD_ROOTS for the
# engine or the bundle to compile (the bundle's shared chat, image and audio
# sources; the codecs' lodepng and audio_decoder). ${FLM_SOURCE_DIR} is src/,
# ${CMAKE_CURRENT_LIST_DIR} the CMake file's own directory.
SOURCE_BUILD_CMAKE = ("src/detail/CMakeLists.txt", "src/test/model_extension_gemma4e/CMakeLists.txt",
                      "src/cmake/FlmImageCodecs.cmake", "src/cmake/FlmAudioCodecs.cmake")
CMAKE_SOURCE = re.compile(r"\$\{(FLM_SOURCE_DIR|CMAKE_CURRENT_LIST_DIR)\}/([^\s\"'()*${}]+)")


def cmake_sources(repo: Path = REPO_ROOT) -> list:
    """The C/C++ files SOURCE_BUILD_CMAKE names one by one, as existing
    absolute paths (its globs cover SOURCE_BUILD_ROOTS only)."""
    root = repo.resolve()
    out = []
    for rel in SOURCE_BUILD_CMAKE:
        cmake = root / rel
        if not cmake.is_file():
            continue
        for var, tail in CMAKE_SOURCE.findall(cmake.read_text(encoding="utf-8", errors="replace")):
            base = root / "src" if var == "FLM_SOURCE_DIR" else cmake.parent
            hit = Path(os.path.normpath(base / tail))
            if hit.suffix.lower() in C_SOURCE and hit.is_file():
                out.append(hit)
    return out


@lru_cache(maxsize=None)
def source_build_headers(repo: Path = REPO_ROOT) -> frozenset:
    """The files outside SOURCE_BUILD_ROOTS that the from-source Gemma4e
    engine and the Gemma4-open bundle compile: the sources SOURCE_BUILD_CMAKE
    names (cmake_sources) and the quoted #includes of all their sources,
    followed transitively, each looked up beside the including file and then
    in SOURCE_BUILD_INCLUDE_DIRS, as the compiler does. Repository paths;
    empty when the roots are not in the checkout."""
    root = repo.resolve()
    dirs = [root / d for d in SOURCE_BUILD_INCLUDE_DIRS]
    todo = [f for r in SOURCE_BUILD_ROOTS if (root / r).is_dir()
            for f in (root / r).rglob("*") if f.is_file() and f.suffix.lower() in C_SOURCE]
    todo += cmake_sources(repo)
    seen: set = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in QUOTED_INCLUDE.findall(text):
            for base in (path.parent, *dirs):
                hit = Path(os.path.normpath(base / name))
                if hit.is_file():
                    todo.append(hit)
                    break
    out = set()
    for path in seen:
        try:
            out.add(path.relative_to(root).as_posix())
        except ValueError:
            continue
    return frozenset(p for p in out if not p.startswith(tuple(r + "/" for r in SOURCE_BUILD_ROOTS)))


def reaches_source_build(path: str, repo: Path = REPO_ROOT) -> bool:
    """Whether the models-from-source or model-extension jobs can see a
    change to path (see SOURCE_BUILD; build-and-test.yml is
    bat_source_change's to say)."""
    return bool(SOURCE_BUILD.match(path)) or path in source_build_headers(repo)

# Tests of shared code kept in an engine's test directory, which name no family:
# test_model_downloader tests src/pull, beside the phi4 corelib tests it came
# with. A change to phi4's own entries shows in the catalog.
SHARED_TESTS = re.compile(r"^src/test/phi4_core/test_model_downloader\.cpp$")

# Files that only serve speech recognition: any change runs the whole ASR
# set. Ported from the paths: filter of the old asr-test.yml and asr_gate.sh,
# with the test scripts moved to npu_test.
ASR_ONLY = re.compile(
    r"^(src/(common|include)/whisper/"
    r"|src/xclbins/Whisper-(V3-Turbo|Medium)-NPU2/"
    r"|src/lib/(xrt|hrx)/[^/]*whisper_npu"
    r"|src/(common|include)/models/qwen3_asr/"
    r"|src/(common|include)/AutoModel/modeling_qwen3_asr[^/]*\.(cpp|hpp)$"
    r"|src/xclbins/Confucius4-R2T2-NPU2/"
    r"|src/lib/(xrt|hrx)/[^/]*qwen3_asr_npu"
    r"|src/(common|include)/audio_process_utils/"
    r"|src/(common|include)/audio/"
    r"|src/common/AutoModel/[^/]*_audio\.cpp$"
    r"|src/detail/gemma4e_npu/gemma4e_audio"
    r"|src/include/(pocketfft|dr_libs)/"
    r"|src/cmake/FlmAudioCodecs\.cmake$"
    r"|src/server/multipart\.(cpp|hpp)$"
    r"|\.github/script/npu_test/suites/(asr|whisper)[^/]*\.py$"
    r"|\.github/script/npu_test/assets/asr_eval/)")
# These host /v1/audio/transcriptions but also every other endpoint, so they
# count only when a changed line is about audio or speech.
ASR_SHARED = re.compile(r"^src/server/(rest_handler|server|server_routes)\.cpp$")
ASR_WORDS = re.compile(r"audio|transcri|whisper|multipart|speech|\basr\b|\bwav\b|mp3|flac"
                       r"|\bogg\b|opus|m4a|\bpcm\b|resampl", re.IGNORECASE)


# The npu_test suites, in run order; "all" when a change is not scoped.
SUITES = ("chat", "serving", "prefix_cache", "api", "embedding", "rerank", "tts", "decision", "asr", "shutdown")

# Test-side files that matter to one suite only. Anything else in npu_test
# (the client, server, harness, plan) runs every suite.
TEST_SCOPES = (
    (r"\.github/script/npu_test/suites/(\w+)\.py$", None),  # the suite itself
    (r"\.github/script/npu_test/console\.py$", {"shutdown"}),
    (r"\.github/script/npu_test/assets/d3_goldens[^/]*\.jsonl$", {"decision"}),
    (r"\.github/script/npu_test/assets/(vision/|test_image1\.jpg$)", {"chat"}),
    (r"src/test/openai_api_test/test_rerank\.py$", {"rerank"}),
    (r"src/test/openai_api_test/test_tts\.py$", {"tts"}),
    (r"src/test/(openai_api_test|openai_usage)/", {"api"}),
    # The Gemma4-open bundle and its NPU tests run with chat (the model-
    # extension contracts are OUTSIDE_BUILD_AND_TEST: cpu-tests.yml).
    (r"src/test/model_extension_(gemma4e|consumer)/"
     r"|src/schemas/|src/cmake/FastFlowLMModelExtension[^/]*\.cmake(\.in)?$", {"chat"}),
)

# The rest of the NPU test harness, what the NPU test jobs run besides the
# package and the tests (build-and-test.yml's "Collect test scripts"): the
# npu_test package (the runner, plan, client, server and reports every suite
# goes through; TEST_SCOPES and ASR_ONLY hold its suites' own files), the
# npu-test action, which turns the changes job's outputs into run.py's
# suites, models, case tiers and sensitivities, and install-package, which
# puts the package under test in place. It belongs to no model family, and,
# as a test does, it can change what any model's cases check, so it
# unconfines as "tests" (UNCONFINE_KINDS), not "shared": a model change
# beside it keeps the server panel. ci_select.py asks the same of it (its
# manifest gives the npu_test package impact harness, the two actions impact
# workflow). build-and-test.yml, which hands the test jobs their inputs among
# every other job's, is not the harness: it counts as shared code, as the
# rest of the CI no family owns does, and a model change beside it runs the
# stand-in panel (in the merge queue too; the nightly tests every family).
NPU_TEST_HARNESS = re.compile(r"^\.github/(script/npu_test/|actions/(npu-test|install-package)/)")


def gpu_suite_test(path: str) -> bool:
    """Whether path tests a suite Test Windows HIPEP runs (TEST_SCOPES,
    GPU_SUITES; not the model-extension tests): the smoke model then runs
    every case (hipep_core_only). ci_select.py asks it too."""
    for pattern, names in TEST_SCOPES:
        m = re.match(pattern, path)
        if m:
            scope = names if names is not None else {m.group(1)}
            return bool(scope & GPU_SUITES) and not EXTENSION_TESTS.match(path)
    return False


# Catalog labels ("label") that mark a model no chat suite tests, and the suite
# that tests it: decision models answer /v1/systemone only (the decision
# suite), embedding models /v1/embeddings, and transcription models (Whisper,
# Cohere Transcribe, r2t2) are the server's ASR model, which the asr suite
# tests (r2t2 through its asr_chat list). Read from the entries, so a new
# family of such models needs no line here. npu_test/plan.py reads the same
# labels from `flm list --json`.
LABEL_SUITES = (("decision", "decision"), ("reranking", "rerank"), ("embeddings", "embedding"),
                ("transcription", "asr"), ("tts", "tts"))
# The same for the known families of such models, for an entry with no label
# or a family the given catalog does not list (a removed one, or no catalog at
# hand).
NON_CHAT_FAMILY_SUITES = {"d3": "decision", "d1": "decision", "embed-gemma": "embedding", "embed-gemma2": "embedding",
                          "bert-embed": "embedding",
                          "whisper-v3": "asr", "whisper": "asr", "r2t2": "asr", "qwen3-asr": "asr",
                          "cohere-transcribe2": "asr", "parakeet-tdt-v2": "asr", "parakeet-tdt-v3": "asr",
                          "qwen3-reranker": "rerank", "qwen3-tts": "tts"}


# Suites whose pr tier lists no fixed model (an 8B reranker is too big for every
# pull request): a change scoped to one of them also picks these families, so the
# pr tier loads a model of them (npu_test/plan.py: touched families).
SUITE_FAMILIES = {"rerank": ("qwen3-reranker",), "tts": ("qwen3-tts",)}


def entry_suite(entry: dict) -> Optional[str]:
    """The suite a non-chat catalog entry belongs to (LABEL_SUITES), None for
    a chat model."""
    labels = entry.get("label")
    labels = labels if isinstance(labels, list) else []
    return next((suite for label, suite in LABEL_SUITES if label in labels), None)


def model_suites(entry: dict) -> set:
    """Every suite one catalog entry needs, by what it is rather than by its
    family: its labelled suite (LABEL_SUITES) for a decision, embedding or
    transcription model, else chat, prefix_cache and api, and asr for a chat
    model with audio. A model the change adds runs them all (new_models)."""
    kind = entry_suite(entry) or NON_CHAT_FAMILY_SUITES.get(family_of(entry))
    if kind:
        return {kind}
    return {"chat", "prefix_cache", "api"} | ({"asr"} if entry.get("asr") else set())


def family_suites(families: Iterable[str], catalog: dict[str, dict]) -> set:
    """The suites that exercise models of these families: each entry's
    labelled suite (LABEL_SUITES), and the chat suites for its chat models."""
    out = set()
    for fam in families:
        fallback = NON_CHAT_FAMILY_SUITES.get(fam)
        kinds = {entry_suite(e) or fallback for e in catalog.values() if family_of(e) == fam} or {fallback}
        out |= kinds - {None}
        if None in kinds:
            # api too: the OpenAI contract (tools, streaming, usage) goes
            # through each family's frontend, and npu_test's pr tier adds a
            # model of every touched family to it (plan.py). Without it an
            # MTP change broke the api suite on its own family unseen
            # (#1252, #1347) until an unrelated push ran every suite.
            out |= {"chat", "prefix_cache", "api"}
            # Chat models with an audio encoder are tested by the asr suite.
            if any(family_of(e) == fam and e.get("asr") and not (entry_suite(e) or fallback)
                   for e in catalog.values()):
                out.add("asr")
    return out


# The CI files Build and Test can run (build_and_test_closure): workflows,
# actions and the scripts in script/ci. A changed one outside the closure is
# OUTSIDE_BUILD_AND_TEST, whatever its name (a new standalone workflow and its
# script, say), so no list of them has to be kept.
CLOSURE_DIRS = (".github/workflows/", ".github/actions/", ".github/script/ci/")
USES_WORKFLOW = re.compile(r"uses:\s*\./\.github/workflows/([\w.-]+\.ya?ml)")
USES_ACTION = re.compile(r"uses:\s*\./\.github/actions/([\w.-]+)")
PY_IMPORT = re.compile(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", re.MULTILINE)


@lru_cache(maxsize=None)
def build_and_test_closure(repo: Path = REPO_ROOT, gone: frozenset = frozenset()) -> Optional[frozenset]:
    """The CI files a Build and Test run can use, as repository paths (an
    action as its directory, ending in /): build-and-test.yml, the workflows
    and actions it calls through uses:, transitively, and the script/ci files
    (bar the test_* unit tests) any of them names (by file name, comments
    included) or imports. A reference counts whether or not its target is in the checkout, so a
    change that deletes or renames away a file Build and Test still names
    (gone: the changed script/ci file names the checkout lacks) is tested,
    and fails there. A mention is enough, so it errs towards testing. None
    when build-and-test.yml cannot be read: then no CI file counts as outside."""
    return ci_closure(repo, ("build-and-test.yml",), gone)


def ci_closure(repo: Path, starts: tuple, gone: frozenset = frozenset()) -> Optional[frozenset]:
    """build_and_test_closure's walk, from the workflows starts names (file
    names under .github/workflows); None when one of them cannot be read.
    Not cached: its callers are, so their tests can clear them."""
    gh = repo / ".github"
    if not all((gh / "workflows" / s).is_file() for s in starts):
        return None
    ci = gh / "script" / "ci"
    # The CI unit tests (test_*) run in the ci-checks job on every event (but
    # for a change of documentation alone or a verified swap commit's
    # binaries: ci-checks' scope) and call no other script: they are neither
    # followed nor collected.
    names = {p.name for p in ci.iterdir() if p.is_file()} if ci.is_dir() else set()
    names = {n for n in names | set(gone) if not n.startswith("test_")}
    named = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True))
                       + r")(?!\w)") if names else None
    out: set = set()
    todo = [gh / "workflows" / s for s in starts]
    while todo:
        path = todo.pop()
        rel = path.relative_to(repo).as_posix()
        if rel in out:
            continue
        out.add(rel)
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        todo += [gh / "workflows" / m for m in USES_WORKFLOW.findall(text)]
        for action in USES_ACTION.findall(text):
            key = f".github/actions/{action}/"
            if key not in out:
                out.add(key)
                todo += [f for f in (gh / "actions" / action).rglob("*") if f.is_file()]
        if named:
            todo += [ci / n for n in set(named.findall(text))]
        if path.suffix == ".py":
            todo += [ci / (m + ".py") for m in PY_IMPORT.findall(text) if m + ".py" in names]
    return frozenset(p for p in out if not (p.startswith(".github/actions/") and not p.endswith("/")))


def unused_ci(path: str, closure: Optional[frozenset]) -> bool:
    """A workflow, action or script/ci file no Build and Test run uses. A
    file in a subdirectory of script/ci counts as used (the closure tracks
    top-level scripts only)."""
    if closure is None or not path.startswith(CLOSURE_DIRS) or devkit_only_areas(path) is not None:
        return False
    if path.startswith(".github/actions/"):
        return "/".join(path.split("/")[:3]) + "/" not in closure
    if path.startswith(".github/workflows/") and not path.endswith((".yml", ".yaml")):
        return False
    if path.startswith(".github/script/ci/") and "/" in path[len(".github/script/ci/"):]:
        return False
    return path not in closure


def outside_build_and_test(files: list[str], repo: Path = REPO_ROOT) -> set:
    """The files among files no Build and Test job uses: OUTSIDE_BUILD_AND_TEST,
    and the CI outside build_and_test_closure (unused_ci), a changed script/ci
    file the checkout lacks still counting as named. decide() sets them
    aside; devkit_swap.py verify --carry lets a push after a swap commit
    change them."""
    gone = frozenset(f.rsplit("/", 1)[1] for f in files
                     if f.startswith(".github/script/ci/") and f.count("/") == 3 and not (repo / f).exists())
    closure = build_and_test_closure(repo, gone)
    return {f for f in files if OUTSIDE_BUILD_AND_TEST.match(f) or unused_ci(f, closure)}


# The workflows that build what goes into a product package: the product
# builds, the Gemma4-open bundle and the dev-kit engines and kernels (staged
# into the packages). build_closure follows them as build_and_test_closure
# does Build and Test (judged, by what they run: see below);
# build-and-test.yml itself, which calls them, counts as a build file
# whatever the closure says (builds_from), but where main's copy judges
# (judged) only by its jobs that build a package (bat_build_change).
BUILD_WORKFLOWS = ("lin-build.yml", "win-build.yml", "model-extension-build.yml",
                   "devkit-engines.yml", "devkit-xclbins.yml")
# Those that build the packages the test jobs install, or build against them
# (the Gemma4-open bundle). The dev-kit builds reach a package only through
# staging, and a run that stages builds its own packages whatever else it
# changes (Decision.builds).
PACKAGE_WORKFLOWS = ("lin-build.yml", "win-build.yml", "model-extension-build.yml")
PACKAGE_BUILD_JOB = re.compile(r"^    uses: \./\.github/workflows/(" + "|".join(map(re.escape, PACKAGE_WORKFLOWS))
                               + r")\s*(#.*)?$", re.MULTILINE)

# The files no product package is built from: documentation, the top-level
# notes, the repository's own configuration, the CI data the test jobs and
# summary read (.github/ci: the suite budgets and the manifest), the npu_test
# harness, its suites and known failures, the dev-kit bench scripts, the
# test assets, and the src/test directories the NPU test jobs check out
# (openai_api_test, openai_usage: no CMake file builds them; the d3_video
# fixtures, which its test reads at run time). A pull request
# made only of these, and of CI files outside build_closure (binary_files),
# can test main's packages instead of building its own (build). Anything
# else under src/, flm-dev-kit/, third_party/, debian/, docker/,
# hrx-integration/, .github/windows-deps/, the root CMake and licence files,
# the Dockerfile and any file this list does not name builds: a new path is
# a build input until it is added here.
NO_BINARY = re.compile(
    r"^(docs/|assets/"
    r"|[^/]+\.md$"
    r"|\.mailmap$|\.gitignore$"
    r"|\.github/(ISSUE_TEMPLATE/|scan_tools_configs/|ci/"
    r"|(PULL_REQUEST_TEMPLATE[^/]*|CODEOWNERS|FUNDING\.yml|dependabot\.yml|actionlint\.yaml"
    r"|hipep-machines\.json)$"
    r"|script/(npu_test|devkit-bench|assets)/)"
    r"|src/test/(openai_api_test|openai_usage|d3_video/fixtures)/)")


# Who judges whether a pull request builds its own packages (build): the
# changes job runs main's copy of this file for it, with --build-judge
# (build-and-test.yml "Judge the build from main's copy"), and main's copy
# of the resolver of main's packages ("Find main's packages"), as the
# carried verdict runs main's copy of its script. The test jobs download
# from whatever run the resolver names without checking again, so the
# pull request's own copies must not judge: a change to them would judge
# itself. Judged by main's copy (judged), the code that decides the reuse
# (DECIDERS) is then no build input, as no package is built from it, and
# build-and-test.yml is one only when a job that builds a package changed
# (bat_build_change). Nor is the CI no build runs: judged, the build
# closure is what BUILD_WORKFLOWS run (runs_closure, the walk
# npu_runs_closure takes for the NPU test jobs): the workflows and actions
# they call through uses:, the script/ci files those name by their path
# outside comments and YAML descriptions (code_text), and what the scripts
# import; a file only a comment names, or a docstring by its bare name, is
# none. Walked by name, comments included (ci_closure), this file, which
# the dev-kit build scripts import, made nearly every CI script its
# comments name a build input (ci_select.py, ci_alert.py,
# hipep_machines.py, merge_reports.py, ...), and a comment in lin-build.yml
# made one of package_plan.py, which Build and Test's changes job runs to
# pick the .debs it builds; so nearly every CI pull request that ran the
# NPU tests built its own packages. A file a build script reads by its
# bare name is no path the walk follows, so test_changes.py BuildJudge
# checks that every file the judged closure names outside comments and
# docstrings is in it (devkit_engine_shards.py reads
# devkit_engine_seconds.json and devkit_xclbin_plan.py reads
# devkit_xclbin_seconds.json, which this file names by their paths). The walk
# follows every import of a file it takes in, so what this file imports
# stays a build input: devkit_check.py, and the bench selection
# (devkit_bench_select.py), which only decide() runs. The pull request's
# own copy (the default here, its detect-changes) keeps the old rule, the
# answer while main has no --build-judge: DECIDERS and build-and-test.yml
# are build inputs whatever changed, and the build closure holds every CI
# file a build workflow, or a file it takes in, names, comments included.


@lru_cache(maxsize=None)
def build_closure(repo: Path = REPO_ROOT, gone: frozenset = frozenset(), judged: bool = False) -> Optional[frozenset]:
    """The CI files a package build can use (BUILD_WORKFLOWS and what they
    call or name, as build_and_test_closure); None when one of them cannot
    be read: then every CI file is a build input. judged (main's copy
    judges): what they run (runs_closure), not what a comment names (see
    above)."""
    if not judged:
        return ci_closure(repo, BUILD_WORKFLOWS, gone)
    if not all((repo / ".github" / "workflows" / w).is_file() for w in BUILD_WORKFLOWS):
        return None
    return runs_closure(repo, BUILD_WORKFLOWS, gone=gone)


def builds_from(path: str, closure: Optional[frozenset], judged: bool = False) -> bool:
    """Whether a product package can be built from path: false only for
    NO_BINARY and for the workflows, actions and top-level script/ci files
    outside build_closure (build-and-test.yml, which calls the builds,
    DECIDERS and a file below a script/ci subdirectory count as build
    files). judged (main's copy judges, closure build_closure's judged
    walk, what the builds run): DECIDERS do not, and build-and-test.yml is
    binary_files' to judge by its jobs."""
    if NO_BINARY.match(path) or (judged and DECIDERS.match(path)):
        return False
    if closure is None or path == BUILD_AND_TEST or DECIDERS.match(path):
        return True
    if path.startswith(".github/actions/"):
        return path.count("/") < 3 or "/".join(path.split("/")[:3]) + "/" in closure
    if path.startswith(".github/workflows/"):
        return "/" in path[len(".github/workflows/"):] or path in closure
    if path.startswith(".github/script/ci/"):
        return "/" in path[len(".github/script/ci/"):] or path in closure
    return True


def binary_files(files: list[str], repo: Path = REPO_ROOT, judged: bool = False, git=None) -> list[str]:
    """The changed files a product package is built from (builds_from);
    judged, the CI by what the builds run (build_closure), and
    build-and-test.yml only when bat_build_change(git) says a job that
    builds one changed."""
    gone = frozenset(f.rsplit("/", 1)[1] for f in files
                     if f.startswith(".github/script/ci/") and f.count("/") == 3 and not (repo / f).exists())
    closure = build_closure(repo, gone, judged)
    builds = bat_build_change(git) is not None if judged and BUILD_AND_TEST in files else None
    return [f for f in files if (builds if judged and f == BUILD_AND_TEST else builds_from(f, closure, judged))]


def add_binary(d: "Decision", files: list[str], repo: Optional[Path] = None, judged: bool = False,
               git=None) -> None:
    """d.binary for changed files, with its reason (decide; ci_select.py
    calls it too), judged by main's copy or not (see above). A file whose
    change reaches no package's behaviour (d.inert) is not one: its packages
    behave as main's."""
    d.binary = [f for f in binary_files(files, repo or REPO_ROOT, judged, git) if f not in d.inert]
    if judged and BUILD_AND_TEST in files and BUILD_AND_TEST not in d.binary:
        d.reasons.append(f"{BUILD_AND_TEST}: no job that builds a package changed (bat_build_change): no build "
                         "input, as main's copy judges it")
    if d.binary:
        d.reasons.append(f"{d.binary[0]}: a product package is built from it -> the run builds its own")
    else:
        d.reasons.append("no changed file is a build input (NO_BINARY, "
                         + ("CI no build runs" if judged else "CI outside build_closure")
                         + ", a model_info.json change no download reads"
                         + (", the code that decides the reuse, judged by main's copy" if judged else "")
                         + "): a pull request may test main's packages")


# What the NPU test jobs run or read besides the package and the CI
# (npu_runs_closure, bat_npu_change): the npu_test harness and its suites,
# the test assets, and the src/test directories they check out (the
# &test-scripts list; the model extension tests are build inputs).
NPU_TEST_FILES = re.compile(r"^(\.github/script/(npu_test|assets)/"
                            r"|src/test/(openai_api_test|openai_usage|d3_video/fixtures)/)")
# A script/ci file run or read by its path (python3 .github/script/ci/x.py,
# a hashFiles key), with either separator.
CI_SCRIPT_PATH = re.compile(r"script[/\\]ci[/\\]([\w.-]+\.(?:py|ps1|sh|json))")
YAML_DESCRIPTION = re.compile(r"^(\s*)description:")


def code_text(text: str, yaml: bool) -> str:
    """The lines of a workflow, action or script that can run something:
    without comment lines and, in YAML, the description: values (an
    action's or an input's, which only document)."""
    out: list = []
    inside = None
    for line in text.splitlines():
        stripped = line.strip()
        if inside is not None and (not stripped or len(line) - len(line.lstrip()) > inside):
            continue
        inside = None
        if not stripped or stripped.startswith("#"):
            continue
        m = YAML_DESCRIPTION.match(line) if yaml else None
        if m:
            inside = len(m.group(1))
            continue
        out.append(line)
    return "\n".join(out)


def runs_closure(repo: Path, starts: tuple, texts: tuple = (), gone: frozenset = frozenset()) -> frozenset:
    """The CI files that run from the workflows starts names (under
    .github/workflows) and from texts (workflow lines): the workflows and
    actions they call through uses:, transitively, every file of such an
    action, and the script/ci files any of those runs or reads by its path
    in a line that can run something (code_text), or a script imports
    (gone: the changed script/ci file names the checkout lacks, which an
    import still reaches, as in ci_closure). Unlike ci_closure, a file name
    a comment, a description or a docstring mentions does not count: only
    what runs."""
    gh = repo / ".github"
    ci = gh / "script" / "ci"
    names = ({p.name for p in ci.iterdir() if p.is_file()} if ci.is_dir() else set()) | set(gone)
    out: set = set()
    todo = [gh / "workflows" / s for s in starts]

    def follow(text: str, suffix: str) -> None:
        code = code_text(text, suffix in (".yml", ".yaml"))
        todo.extend(gh / "workflows" / m for m in USES_WORKFLOW.findall(code))
        for action in USES_ACTION.findall(code):
            key = f".github/actions/{action}/"
            if key not in out:
                out.add(key)
                todo.extend(f for f in (gh / "actions" / action).rglob("*") if f.is_file())
        todo.extend(ci / n for n in set(CI_SCRIPT_PATH.findall(code)))
        if suffix == ".py":
            todo.extend(ci / (m + ".py") for m in PY_IMPORT.findall(code) if m + ".py" in names)

    for text in texts:
        follow(text, ".yml")
    while todo:
        path = todo.pop()
        rel = path.relative_to(repo).as_posix()
        if rel in out:
            continue
        out.add(rel)
        if path.is_file():
            follow(path.read_text(encoding="utf-8", errors="replace"), path.suffix)
    return frozenset(p for p in out if not (p.startswith(".github/actions/") and not p.endswith("/")))


@lru_cache(maxsize=None)
def npu_runs_closure(repo: Path = REPO_ROOT) -> Optional[frozenset]:
    """The CI files the product package builds (PACKAGE_WORKFLOWS) and the
    NPU test jobs (npu_bat_view of build-and-test.yml) run (runs_closure).
    None when one of them cannot be read or viewed: then every CI file
    counts as run."""
    workflows = repo / ".github" / "workflows"
    try:
        view = npu_bat_view((repo / BUILD_AND_TEST).read_text(encoding="utf-8"))
    except (OSError, UnknownWorkflowShape):
        return None
    if not all((workflows / w).is_file() for w in PACKAGE_WORKFLOWS):
        return None
    return runs_closure(repo, PACKAGE_WORKFLOWS, ("\n".join(line for lines in view.values() for line in lines),))


def in_ci_closure(path: str, closure: frozenset) -> bool:
    """Whether a workflow, action or script/ci file is in closure (an
    action by its directory; a file below a script/ci subdirectory always
    is, as for unused_ci). False for any other path."""
    if path.startswith(".github/actions/"):
        return "/".join(path.split("/")[:3]) + "/" in closure
    if path.startswith(".github/workflows/"):
        return path in closure
    if path.startswith(".github/script/ci/"):
        return "/" in path[len(".github/script/ci/"):] or path in closure
    return False


# Whether a pull request runs its product builds and NPU test jobs (npu),
# judged by main's copy (--npu-judge: build-and-test.yml "Judge the NPU
# tests from main's copy", as the build is judged, so a pull request does
# not judge itself), and whether its merge queue entry does (--queue-judge,
# below). A pull request whose change can alter neither the packages they
# test nor the code that runs in them runs none. That is when the change
# stages no dev-kit file, runs no models-from-source job and changes no MSI
# or .deb input (msi, deb: the hosted MSI smoke test and the .deb builds
# need run "true" as well, msi_smoke.py included), and every changed file
# that counts (not documentation, OUTSIDE_BUILD_AND_TEST, CI outside
# build_and_test_closure, the bench CI or an inert model_info.json change)
# is:
#   - CI no product build or NPU test job runs (npu_runs_closure, which
#     counts what runs, not what a comment names, as the judged
#     build_closure does and build_and_test_closure does not);
#   - build-and-test.yml with its package builds and NPU test jobs unchanged
#     (bat_build_change, bat_npu_change);
#   - the kernel build image (DEVKIT_ONLY), or another NO_BINARY file no NPU
#     test reads (NPU_TEST_FILES).
# That leaves the CI that decides and reports (changes.py and the other
# deciders; the changes, summary and ci-checks jobs and the scripts only
# they run; hipep-machines.json) and the dev-kit CI, whose smoke build still
# runs. Of it, what steers the NPU jobs without running in them (changes.py
# and detect-changes, the changes job and its outputs, the HIPEP matrix, the
# package set) can change what they are asked to test, and no NPU job runs
# with its new values before it merges: its merge queue entry skips them
# too (the rule below), and runs them only while CI_MQ_JUDGE is "off". A
# change that breaks how the NPU jobs take those values first fails on the
# next pull request or merge queue entry that runs NPU tests, whose own
# change then looks at fault, or on the nightly for the values it uses. The
# values only a pull request's selection gives (panel, families-only,
# one-model-families, kernel-models, hipep-smoke, api-modules) the nightly
# never produces: detect-changes sets every suite, source and hipep for it.
#
# The merge queue entry (--queue-judge, on merge_group: the same step, with
# the entry's own change, merge_group.base_sha to its head) builds no
# package and runs no NPU test job by the same rule, where a changed file
# may also be NPU test code no package is built from (NPU_TEST_FILES: the
# npu_test harness and suites, the test assets, the API test scripts; the
# CI unit tests are OUTSIDE_BUILD_AND_TEST, nothing for either judge), but
# only once the GitHub API shows that its pull request's own run tested
# that code on the NPU (pr_npu_run; --queue-ref names the pull request). A
# passing summary on its head does not show it: a draft's run passes with
# every NPU job held (npu-gate), and the run that marking it ready starts
# gets its summary check only when its other jobs are done, so until then
# the pull request can be queued on the draft's. With that run found, the
# queue need not run those suites again: what that leaves untested, the
# test code against the product changes main gained since, the nightly
# tests. Anything else runs the pull request's selection there, as before:
# product code, the dev kit, a catalog record a download reads, the package
# builds, the NPU job wiring, the npu-test and install-package actions
# (npu_runs_closure), NPU test code no run of its pull request is known to
# have tested, and whatever the rules cannot read. A pull request keeps
# running its NPU tests for NPU test code.

# A merge queue entry's ref (merge_group.head_ref), which names its pull
# request, as npu-gate reads it: gh-readonly-queue/<base>/pr-<n>-<commit>.
QUEUE_REF = re.compile(r"^refs/heads/gh-readonly-queue/.+/pr-([0-9]+)-[0-9a-f]+$")
# Test Linux and Test Windows XRT, both parts: a pull request's run whose
# Linux XRT passed while its Windows XRT did not (the NPU scope's Windows
# XRT gate skips it on a pull request alone: npu_scope.py win_xrt_runs)
# tested its NPU test code on Linux only, and so its entry runs them.
LINUX_XRT_JOBS = ("Test Linux XRT portable", "Test Linux XRT portable (chat)")
WINDOWS_XRT_JOBS = ("Test Windows XRT", "Test Windows XRT (chat)")
# The self-hosted test jobs of build-and-test.yml, which npu-gate holds for a
# draft (the NPU product tests and their chat parts, Test Windows HIPEP, the
# install tests): the carried verdict's NPU_TEST_JOB, which
# test_npu_judge.py keeps this equal to.
NPU_TEST_JOB = re.compile(r"^(Test|Install test) (Linux|Windows) ")
# How long the API reads wait before trying again a 5xx answer or a network
# error, and how many of a run's jobs a page lists (GitHub answers 502 to 100
# of a large run's).
GITHUB_PAUSES = (3, 10)
JOBS_PER_PAGE = 30


class GitHubError(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GitHub:
    """The GitHub REST reads pr_npu_run makes, with the job's token. The
    tests replace it with a fake of the same method. No redirect is
    followed: it would carry the token elsewhere."""

    def __init__(self, repository: str, token: str, base: str = "https://api.github.com"):
        self.repository, self.token, self.base = repository, token, base.rstrip("/")

    def get(self, path: str, params: Optional[dict] = None):
        url = f"{self.base}/repos/{self.repository}/{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json", "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "changes-queue-judge"})
        opener = urllib.request.build_opener(_NoRedirect)
        for pause in (*GITHUB_PAUSES, None):
            try:
                with opener.open(req, timeout=30) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if pause is None or exc.code < 500:
                    raise GitHubError(f"GitHub API {path}: HTTP {exc.code}") from None
            except (urllib.error.URLError, OSError, HTTPException, ValueError) as exc:
                if pause is None:
                    raise GitHubError(f"GitHub API {path}: {exc!r}") from None
            time.sleep(pause)
        raise GitHubError(f"GitHub API {path}: no answer")


def _record(value) -> dict:
    return value if isinstance(value, dict) else {}


def pr_newest_run(api, queue_ref: str) -> tuple[Optional[dict], list, str, str]:
    """(the run, its latest attempt's jobs, which head it is on, "") for the
    pull request a merge queue entry's ref names (QUEUE_REF): the newest
    completed pull_request run of Build and Test on its head, with its jobs
    as the jobs API's filter=latest lists them. Newer runs still in
    progress at their first attempt (the one marking a draft ready starts)
    are passed over; a re-run in progress is not, as its result is not
    known yet. (None, [], which head, why not) otherwise, a GitHub API
    failure included. pr_npu_run judges that run; the NPU scope's merge
    queue rule (npu_scope.py tested_run) reads the parts it passed and its
    attempt, or those of the run whose staged files its verified swap
    commit holds."""
    m = QUEUE_REF.match(queue_ref or "")
    if not m:
        return None, [], "", f"the merge queue ref {queue_ref or '(none)'} names no pull request"
    number = int(m.group(1))
    where = f"pull request #{number}'s head"
    try:
        head = str(_record(_record(api.get(f"pulls/{number}")).get("head")).get("sha") or "")
        if not SHA.match(head):
            return None, [], where, f"pull request #{number} names no head commit"
        where = f"pull request #{number}'s head {head[:10]}"
        listed = _record(api.get(f"actions/workflows/{Path(BUILD_AND_TEST).name}/runs",
                                 {"event": "pull_request", "head_sha": head, "per_page": 100})).get("workflow_runs")
        runs = [r for r in listed if isinstance(r, dict) and r.get("event") == "pull_request"
                and r.get("head_sha") == head and str(r.get("id")).isdigit()] if isinstance(listed, list) else []
        runs.sort(key=lambda r: (str(r.get("created_at")), int(r["id"])), reverse=True)
        run = None
        for r in runs:
            if r.get("status") == "completed":
                run = r
                break
            if str(r.get("run_attempt") or 1) != "1":
                return None, [], where, f"run {r['id']} on {where} is being re-run: its result is not known yet"
        if run is None:
            return None, [], where, f"no completed pull_request run of Build and Test on {where}"
        jobs = latest_jobs(api, run["id"])
    except GitHubError as exc:
        return None, [], where, str(exc)
    return run, jobs, where, ""


def latest_jobs(api, run_id) -> list:
    """A run's jobs as the jobs API's filter=latest lists them (its latest
    attempt's), a page of JOBS_PER_PAGE at a time; GitHubError when a page
    cannot be read."""
    jobs: list = []
    for page in range(1, 21):
        items = _record(api.get(f"actions/runs/{run_id}/jobs",
                                {"filter": "latest", "per_page": JOBS_PER_PAGE, "page": page})).get("jobs")
        items = items if isinstance(items, list) else []
        jobs += [j for j in items if isinstance(j, dict)]
        if len(items) < JOBS_PER_PAGE:
            break
    return jobs


def pr_npu_run(api, queue_ref: str) -> tuple[Optional[str], str]:
    """(the run, which it is) when the pull request a merge queue entry's ref
    names (QUEUE_REF) had its head tested on the NPU: the newest completed
    pull_request run of Build and Test on that head (pr_newest_run) passed
    its summary job and ran an NPU test job (NPU_TEST_JOB) that passed, in
    its latest attempt, and, when its Test Linux XRT passed, a Test Windows
    XRT job that passed too: one the NPU scope's Windows XRT gate skipped
    (CI_WIN_XRT_GATE) left that test to the queue, so the entry runs its
    selection, Windows XRT among it. (None, why not) otherwise, a GitHub
    API failure included."""
    run, jobs, where, why = pr_newest_run(api, queue_ref)
    if run is None:
        return None, why
    name = f"run {run['id']}, the newest completed one on {where},"
    summary = next((j for j in jobs if j.get("name") == "summary"), None)
    if summary is None or summary.get("conclusion") != "success":
        return None, (f"{name} did not pass its summary job "
                      f"({summary.get('conclusion') if summary else 'not listed'})")
    if not any(NPU_TEST_JOB.match(str(j.get("name"))) and j.get("conclusion") == "success" for j in jobs):
        return None, f"{name} ran no NPU test job that passed (e.g. a draft's run without the run-npu label)"
    passed = {str(j.get("name")) for j in jobs if j.get("conclusion") == "success"}
    if passed & set(LINUX_XRT_JOBS) and not passed & set(WINDOWS_XRT_JOBS):
        return None, (f"{name} did not run its Test Windows XRT (the Windows XRT gate, CI_WIN_XRT_GATE): the entry "
                      "runs its selection")
    return str(run["id"]), f"run {run['id']} on {where}"


def add_npu(d: "Decision", files: Optional[list[str]], git=None, repo: Optional[Path] = None,
            queue: bool = False, npu_run=None) -> None:
    """d.npu and its reason, for main's copy judging a pull request, or with
    queue its merge queue entry (see above): False only for a pull request
    whose selected builds and NPU tests would test nothing its change can
    alter, or an entry whose change is that or NPU test code its pull
    request's run tested on the NPU. npu_run (queue only) is called once,
    when NPU test code is all that is left to judge: (the run, which it is)
    or (None, why not), as pr_npu_run answers; without it, no run is
    known."""
    who = "the merge queue entry" if queue else "the pull request"
    why = None
    tested: list = []
    how = ""
    if queue and not d.merge_group:
        why = "not a merge queue entry"
    elif not queue and not d.pull_request:
        why = "not a pull request"
    elif not d.run_tests:
        why = "no NPU test is selected"
    elif not files:
        why = "the changed files are unknown"
    elif d.devkit_stage():
        why = "it stages dev-kit files into the product builds"
    elif d.source_build:
        why = "it runs the models-from-source and extension jobs"
    elif d.msi or d.deb:
        # The MSI smoke test and the .deb builds need run "true" too.
        why = "an MSI or .deb input changed (msi, deb): it builds and tests its own MSI or .debs"
    root = repo or REPO_ROOT
    rest: list = []
    if why is None:
        unused = outside_build_and_test(files, root)
        rest = [f for f in files if not is_non_code(f) and f not in unused and f not in d.inert
                and not BENCH_CI.match(f)]
        closure = npu_runs_closure(root)
        for f in rest:
            if f == BUILD_AND_TEST:
                change = bat_build_change(git) or bat_npu_change(git)
                if change:
                    why = f"{f}: {change}, which a package build or an NPU test job reads"
            elif f.startswith(CLOSURE_DIRS):
                if closure is None or in_ci_closure(f, closure):
                    why = f"{f}: a package build or an NPU test job runs it (npu_runs_closure)"
            elif NPU_TEST_FILES.match(f):
                if queue:
                    tested.append(f)
                else:
                    why = f"{f}: the NPU test jobs run or read it (NPU_TEST_FILES)"
            elif not (NO_BINARY.match(f) or devkit_only_areas(f) is not None):
                why = f"{f}: a product package is built from it"
            if why:
                break
        if why is None and not rest:
            why = "no changed file is one this judges"
        if why is None and tested:
            run, how = npu_run() if npu_run else (None, "no merge queue ref names its pull request (--queue-ref)")
            if run is None:
                why = (f"{tested[0]}: NPU test code (NPU_TEST_FILES) no run of its pull request is known to have "
                       f"tested on the NPU ({how})")
    d.npu = why is not None
    if why:
        d.reasons.append(f"NPU tests: {why} -> {who} runs its product builds and NPU test jobs "
                         "(as main's copy judges it)")
    elif queue:
        ci = [f for f in rest if f not in tested]
        parts = ([f"{len(ci)} {'is' if len(ci) == 1 else 'are'} no part of a package build or an NPU test job "
                  f"(e.g. {ci[0]})"] if ci else []) + \
                ([f"{len(tested)} {'is' if len(tested) == 1 else 'are'} NPU test code its pull request's own run "
                  f"tested on the NPU ({how}; NPU_TEST_FILES, e.g. {tested[0]})"] if tested else [])
        d.reasons.append(f"NPU tests: {len(rest)} changed file(s): {'; '.join(parts)} -> the merge queue entry "
                         "builds no package and runs no NPU test job (as main's copy judges it); they next run with "
                         "this change on the next pull request or entry that runs them, and on the nightly")
    else:
        d.reasons.append(f"NPU tests: {len(rest)} changed file(s), e.g. {rest[0]}, are no part of a package build "
                         "or an NPU test job -> the pull request builds no package and runs no NPU test job (as "
                         "main's copy judges it); its merge queue entry runs them unless main's copy judges it so "
                         "there too (--queue-judge)")


def is_non_code(path: str) -> bool:
    return bool(NON_CODE.match(path))


class Git:
    """The diff range; None from any method means git could not answer."""

    def __init__(self, repo: Path, base: str, head: str):
        self.repo, self.base, self.head = repo, base, head
        # Diff from the merge base, as base...head does, so a pull request
        # is judged by its own commits rather than by what main gained since.
        self.merge_base = self._git("merge-base", base, head)
        if self.merge_base:
            self.merge_base = self.merge_base.strip()

    def _git(self, *args: str) -> Optional[str]:
        try:
            res = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(self.repo), *args],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
        except OSError:
            return None
        return res.stdout if res.returncode == 0 else None

    def files(self) -> Optional[list[str]]:
        # --no-renames lists both sides of a rename, so a file moved out of
        # an engine directory still counts against that engine.
        out = self._git("diff", "--name-only", "--no-renames", f"{self.base}...{self.head}")
        return None if out is None else [l for l in out.splitlines() if l.strip()]

    def changed_lines(self, paths: list[str]) -> Optional[str]:
        out = self._git("diff", "-U0", f"{self.base}...{self.head}", "--", *paths)
        if out is None:
            return None
        return "\n".join(l for l in out.splitlines()
                         if l[:1] in ("+", "-") and not l.startswith(("+++", "---")))

    def diff_u0(self, path: str) -> Optional[str]:
        """One file's diff without context (the bench selection reads which
        lines of a Makefile changed)."""
        return self._git("diff", "-U0", "--no-renames", f"{self.base}...{self.head}", "--", path)

    def show(self, rev_side: str, path: str) -> Optional[str]:
        rev = self.merge_base if rev_side == "base" else self.head
        return self._git("show", f"{rev}:{path}") if rev else None

    def prefetch(self, paths: list[str]) -> None:
        """Fetches both sides of paths in one request in a partial clone (the
        changes job checks out blob:none), where each show() of a blob it
        lacks would fetch that blob alone: git diff fetches the blobs it
        compares in one batch."""
        if paths and self.merge_base:
            self._git("diff", "--numstat", "--no-renames", f"{self.base}...{self.head}", "--", *paths)

    def _git_bytes(self, *args: str, stdin: Optional[bytes] = None) -> Optional[bytes]:
        """_git's output as git wrote it: bytes, no newline translated."""
        try:
            res = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(self.repo), *args],
                                 input=stdin, capture_output=True)
        except OSError:
            return None
        return res.stdout if res.returncode == 0 else None

    def raw_diff(self, paths: list[str]) -> Optional[dict]:
        """path -> (status, base mode, head mode, base blob, head blob) for
        each of paths base...head changes (git diff --raw: the file mode,
        its executable bit or a symlink, which neither side's text shows),
        in one call; None when git cannot tell (python_sides)."""
        if not self.merge_base:
            return None
        out = self._git_bytes("diff", "--raw", "-z", "--no-renames", "--no-abbrev", f"{self.base}...{self.head}",
                              "--", *(f":(literal){path}" for path in paths))
        if out is None:
            return None
        fields, entries = out.split(b"\0"), {}
        for meta, path in zip(fields[0::2], fields[1::2]):
            parts = meta.decode("ascii", "replace").lstrip(":").split()
            if len(parts) != 5:
                return None
            entries[path.decode("utf-8", "replace")] = (parts[4], *parts[:4])
        return entries

    def head_blobs(self, paths: list[str]) -> Optional[dict]:
        """path -> its blob id at the head, "" for one the head has no file
        at, for each of paths, in one git ls-tree (trees only: a blob:none
        clone fetches nothing for it); None when git cannot tell (head_blobs,
        kernel_index)."""
        out = self._git_bytes("ls-tree", "-z", self.head, "--", *(f":(literal){path}" for path in paths))
        if out is None:
            return None
        found = {}
        for record in out.split(b"\0"):
            meta, tab, path = record.partition(b"\t")
            parts = meta.decode("ascii", "replace").split()
            if tab and len(parts) == 3 and parts[1] == "blob":
                found[path.decode("utf-8", "replace")] = parts[2]
        return {path: found.get(path, "") for path in paths}

    def blobs(self, ids: list[str]) -> Optional[dict]:
        """blob id -> its bytes as git stores them (no newline translated),
        for every one of ids, in one git cat-file --batch; None when git
        cannot give one (python_sides)."""
        out = self._git_bytes("cat-file", "--batch", stdin="".join(f"{i}\n" for i in ids).encode("ascii"))
        found, at = {}, 0
        try:
            while out is not None and at < len(out):
                end = out.index(b"\n", at)
                name, kind, size = out[at:end].decode("ascii").split()
                if kind != "blob":
                    return None
                found[name] = out[end + 1:end + 1 + int(size)]
                at = end + 2 + int(size)
        except ValueError:
            return None
        return found if out is not None and set(ids) <= set(found) else None

    def last_swap(self) -> Optional[str]:
        """The newest commit since the merge base whose message carries the
        dev-kit swap trailer (devkit_swap.py TRAILER_RUN), or None."""
        if not self.merge_base:
            return None
        out = self._git("rev-list", "-n", "1", f"--grep=^{SWAP_TRAILER}:", f"{self.merge_base}..{self.head}")
        return (out or "").strip() or None

    def files_since(self, commit: str) -> Optional[list[str]]:
        """The files head changes against commit (merges from main included)."""
        out = self._git("diff", "--name-only", "--no-renames", commit, self.head)
        return None if out is None else [l for l in out.splitlines() if l.strip()]


@dataclass
class Decision:
    run_tests: bool = True
    families: set = field(default_factory=set)
    # The families a frontend (FRONTEND) reaches, and those other code every
    # model of theirs runs reaches (an engine's headers, library or tests, a
    # core backend, a SUBSYSTEMS entry's code, a model's backend
    # registration or engine link line): a pull request or a merge queue
    # entry tests one model of each that families lacks (one_model_families;
    # add_family_hit).
    frontend_families: set = field(default_factory=set)
    code_families: set = field(default_factory=set)
    # The catalog entries whose kernels a changed file under src/xclbins/
    # <folder>/ is (xclbin_folder_models) -> their family: the models the
    # change reaches through their kernels (add_family_hit).
    kernel_models: dict = field(default_factory=dict)
    # The changed kernels by output (KernelIndex) -> {model id: family} of
    # the models a runner runs that load it: a pull request or a merge queue
    # entry requires the smallest of each output no model it tests anyway
    # loads (kernel_selection). None once a changed kernel could not be
    # mapped: one model per family of kernel_models instead.
    kernel_outputs: Optional[dict] = field(default_factory=dict)
    # Model id -> (download_size, catalog_size, whether a runner runs it),
    # for the models in kernel_models and kernel_outputs (KernelIndex.sizes).
    kernel_sizes: dict = field(default_factory=dict)
    asr_full: bool = False
    switch_arrival_canary: bool = False
    # None: every suite. Otherwise the suites every changed file is scoped to.
    suites: Optional[set] = field(default_factory=set)
    # A changed file reaches an oga-hipep model (every suite running does too).
    hipep: bool = False
    # A changed file reaches the models-from-source or model-extension jobs
    # (reaches_source_build).
    source_build: bool = False
    # NPU catalog entries no runner has yet (see new_downloads).
    new_models: list = field(default_factory=list)
    # The oga-hipep entries with weights no runner has yet (new_downloads'
    # GPU half, and entries moved onto the GPU).
    gpu_models: set = field(default_factory=set)
    # Test Windows HIPEP was reached in a way not known file by file (the
    # changed files unknown or none, a catalog that cannot be compared or
    # whose fields every entry reads): it tests the whole GPU panel on every
    # event instead of the smoke test (hipep_smoke).
    hipep_full: bool = False
    # The families of the oga-hipep entries edited without new weights:
    # Test Windows HIPEP tests the smallest model of each (hipep_families).
    gpu_edit_families: set = field(default_factory=set)
    # The families with a GPU entry whose code the change reaches on the GPU
    # path (gpu_path_hit: their frontend, an oga-hipep file naming them):
    # Test Windows HIPEP tests the smallest model of each (hipep_families).
    gpu_path_families: set = field(default_factory=set)
    # Each family with an oga-hipep entry -> its smallest one, by catalog
    # size (gpu_smallest_models; the head catalog): what hipep_smoke adds.
    gpu_smallest: dict = field(default_factory=dict)
    # A changed file is the oga-hipep backend's own code (GPU_BACKEND_CODE),
    # or a test of a suite Test Windows HIPEP runs (gpu_suite_test): the
    # smoke model then runs every case (hipep_core_only).
    gpu_backend_code: bool = False
    gpu_suite_change: bool = False
    # Dev-kit areas (DEVKIT_AREAS) a changed flm-dev-kit/ file needs.
    devkit_areas: set = field(default_factory=set)
    # The areas something other than the dev-kit CI or a shipped kernel
    # selected: source the dev-kit builds read (devkit_stage).
    source_areas: set = field(default_factory=set)
    # Catalog families of the dev-kit engines the change touches.
    devkit_families: set = field(default_factory=set)
    # The engines devkit-engines builds (devkit_engines); None: every one.
    devkit_build: Optional[set] = None
    # The changed dev-kit CI files that select the dev-kit jobs (DEVKIT_CI;
    # build-and-test.yml when a dev-kit job changed): every dev-kit area.
    devkit_ci: list = field(default_factory=list)
    # They alone selected the dll area: no dev-kit engine source, library
    # the engines link, HRX pin or unknown file did. devkit-engines then
    # makes the smoke build (devkit_engines "smoke").
    devkit_smoke: bool = False
    # Changed kernel build image files (DEVKIT_ONLY).
    image_only: list = field(default_factory=list)
    # The runtimes whose dev-kit engines devkit-engines builds and
    # devkit-stage stages (devkit_runtimes; HRX_PIN).
    devkit_runtimes: tuple = ("xrt", "hrx")
    # The first changed dev-kit engine or kernel source (is_bench_source), or
    # a reason for benching when the changed files are unknown; None: no
    # source changed. The benches run only when Build and Test also builds
    # something to bench (bench()).
    bench_source: Optional[str] = None
    # Which models the benches bench (devkit_bench_select.Selection); None
    # when not asked (no source or catalog change).
    bench_selection: Optional[object] = None
    # Changed bench CI files (BENCH_CI), which Build and Test leaves alone.
    bench_ci: list = field(default_factory=list)
    # Changed files no Build and Test job uses (OUTSIDE_BUILD_AND_TEST).
    outside: list = field(default_factory=list)
    # Changed files whose change no package reads: src/model_info.json when
    # only records of files no catalog entry downloads changed
    # (inert_model_info), and on a pull request a Python file whose change is
    # comments or formatting alone (comment_only_python) and the dev-kit
    # build timings (timing_table_edit; drop_unchanged). Nothing is built or
    # tested for them.
    inert: list = field(default_factory=list)
    # Changed package and installer files no test observes (BUILD_ONLY).
    build_only: list = field(default_factory=list)
    # A pull request builds the Ubuntu 24.04 .debs (deb, DEB_INPUTS).
    deb: bool = True
    # A pull request smoke-tests its MSI on a hosted runner (msi, MSI_INPUTS).
    msi: bool = True
    # The changed files a product package is built from (binary_files);
    # None: the changed files are unknown or none.
    binary: Optional[list] = None
    # Whether a pull request (--npu-judge) or its merge queue entry
    # (--queue-judge) runs its NPU test jobs, as main's copy judges it
    # (add_npu); None when not asked, and then no npu output.
    npu: Optional[bool] = None
    # The run is a pull request's (--event pull_request): only it may reuse
    # main's packages (build).
    pull_request: bool = False
    # The run is a merge queue entry's (--event merge_group): it selects as
    # its pull request's run does (pr_selection), the HIPEP smoke test
    # (hipep_smoke) among it.
    merge_group: bool = False
    # The run is a push's (--event push), to main or a tag: with known
    # changed files it gets the HIPEP smoke test too (hipep_smoke).
    push: bool = False
    # A file the dev-kit catalog check reads changed (DEVKIT_CATALOG).
    devkit_catalog: bool = False
    # Only shipped kernels (SHIPPED_KERNEL) selected the xclbin area.
    xclbin_compare_only: bool = False
    # The head is a verified dev-kit swap commit (devkit_swap.py verify).
    swap_verified: bool = False
    # The swap commit whose verdict the head carries, when it is no swap
    # commit itself (devkit_swap.py verify --carry); "" otherwise.
    swap_carried: str = ""
    # The API test modules the change adds or edits (api_modules, API_TEST_MODULE).
    api_modules: list = field(default_factory=list)
    # Why some changed product file reaches beyond the families it names
    # (families_only): the first such file's reason; None while every one is
    # confined to its families.
    unconfined: Optional[str] = None
    # The kinds of every such file (UNCONFINE_KINDS, unconfine): beside the
    # families a pull request touches, code no family owns alone ("shared")
    # runs the stand-in panel (model_panel), unless some of it is the HTTP
    # plumbing (panel_kinds "http"), which keeps its panel; a test or harness
    # file or speech code keeps the server panel.
    unconfined_kinds: set = field(default_factory=set)
    # The dev-kit change needs every engine's families (add_devkit_families).
    devkit_everything: bool = False
    # panel (see the docstring): the kinds of shared code the changed files
    # are ("http" for the HTTP plumbing, "server" for anything else no family
    # owns; add_panel), and the first changed file whose reach is not known
    # file by file, which keeps the whole tier: a catalog change that cannot
    # be compared, or that every model reads, or that names no family; a
    # dev-kit file no engine list places (devkit_wide).
    panel_kinds: set = field(default_factory=set)
    tier_block: Optional[str] = None
    # The pull request's Test models line (apply_models_line): the catalog
    # models it names, in its order; None without a line, and off a pull
    # request and its merge queue entry. test_gpu: those of them the
    # oga-hipep backend runs (Test Windows HIPEP's); the NPU runs the rest.
    # test_full_api: those it marks "(full api)" (TEST_MODELS_FULL_API), in
    # its order, which keep the whole api contract wherever they stand.
    # api_line_cap: whether the XRT jobs' api suite caps a family's later
    # models on the line (--api-line-cap, the repository variable
    # CI_API_LINE_CAP; off: test_models_api is empty and the report shows
    # no cap).
    test_models: Optional[list] = None
    test_gpu: list = field(default_factory=list)
    test_full_api: list = field(default_factory=list)
    api_line_cap: bool = True
    # The catalog entries model_list.json has on both sides, edited: their
    # families run in full (families), the Test models report names each
    # that no listed model is and that has no new weights (new_models, which
    # join the list; models_line_report), and a listed one keeps the whole
    # api contract (models_full_api). In no output but test_models_api's
    # marks.
    edited_models: set = field(default_factory=set)

    def unconfine(self, why: str, kind: str) -> None:
        """A changed product file reaches beyond the families it names: why
        (the first such file's reason is the one kept, unconfined), and of
        what kind (UNCONFINE_KINDS; every file's is kept, unconfined_kinds),
        which decides between the server panel and the stand-in one
        (model_panel)."""
        if kind not in UNCONFINE_KINDS:
            raise ValueError(f"unconfine kind {kind!r} is not one of {', '.join(UNCONFINE_KINDS)}")
        if self.unconfined is None:
            self.unconfined = why
        self.unconfined_kinds.add(kind)

    def panel(self) -> str:
        """panel (see the docstring): on a pull request or its merge queue
        entry (pr_selection) whose change reaches beyond the families it
        names, every product test job's chat suite runs a panel of small
        models (npu_test plan.py PANELS) instead of one model of every
        family; the touched families' and the required models still run,
        and the other suites keep their lists. "http" for the HTTP plumbing
        alone (HTTP_PANEL); "server" for anything else: code no family owns
        (the server, the chat formats, the NPU runtime, the AutoModel glue),
        the tests and harness, speech code, or every dev-kit engine rebuilt
        from shared code. "model", the stand-in panel, in place of "server"
        for a model change that reaches beyond its families only through
        code no family owns, none of it the HTTP plumbing, whose change keeps
        "http" or "server" (model_panel). A fault that shows on other models
        only is the nightly's to find (the full tier): the merge queue runs
        the same panel. Empty when the change is confined to its families
        (families_only; a new model's lines in the AutoModel registries and
        the engine link list are, model_wiring, but a speech family's), when
        its reach is not known file by file (tier_block; the changed files
        unknown), and on every other event, which keep the whole tier."""
        if not (self.pr_selection() and (self.run_tests or self.devkit_families)) or self.tier_block \
                or not (self.panel_kinds or self.devkit_everything):
            return ""
        if self.model_panel():
            return "model"
        return "http" if self.panel_kinds == {"http"} and not self.devkit_everything else "server"

    def model_panel(self) -> bool:
        """Whether a pull request's panel, when it runs one, is the stand-in
        ("model"): the change touches model families (families,
        frontend_families, code_families, kernel_models, new_models or
        devkit_families: a model's own pull request, as a rule; a family's
        code outside the per-engine layout, SUBSYSTEMS, such as the rerank
        endpoint or the embedding and decision engines, counts as its
        family's), and every file that
        reaches beyond them is code no family owns (unconfined_kinds
        "shared") other than the HTTP plumbing (below), such as
        src/include/minja/minja.hpp, the Jinja engine every chat template
        goes through, which a new model's template may need fixed. The
        product test jobs then run one stand-in model for that code
        (npu_test plan.py PANELS["model"], qwen3:0.6b, a 0.6 GB model that
        reasons with a switch; pictures and tools are the touched families'
        own models', audio the asr suites', which this panel leaves out) in
        chat, api and prefix_cache, beside the touched families and the new
        models (in prefix_cache the new models only), and leave the other
        suites' fixed models out, as families_only does:
        a model change whose shared code another model would show broken is
        the nightly's to find (the full tier), as the merge queue runs the
        same panel. A test or harness file
        (TEST_SCOPES, NPU_TEST_HARNESS: the npu_test package and the
        npu-test and install-package actions) or speech code (kinds "tests",
        "speech"), every dev-kit engine rebuilt (devkit_everything) and a
        change asr_full reads as speech (an audio line in the shared server
        files, ASR_SHARED, which the asr and asr_chat lists the stand-in
        leaves out would test) keep the server panel; so does a change that
        touches no family, for which no model would stand beside the
        stand-in.

        The HTTP plumbing (HTTP_PANEL: the four headers add_panel records as
        panel_kinds "http", which alone run the http panel) is code no
        family owns too, but beside a model change it keeps the panel it
        gives without one: "http" when it is the only such code, "server"
        beside other code no family owns. Every request goes through it (the
        request checks, which routes take the NPU queue, the error bodies),
        and with those panels the suites keep their fixed models for it, the
        serving suite's (the server around the model: a full queue's 503, a
        cancelled request, an unknown model) among them, which the stand-in
        leaves out. Those four headers only: the rest of the server code the
        serving suite tests (the NPU queue and its 503 in
        WebServer::handle_request, server.cpp and accelerator_queue.hpp; the
        /api/cancel route, server_routes.cpp; /v1/models and the model
        switch, rest_handler.cpp) is code no family owns like any other, so
        beside a model change it runs the stand-in and no serving case, and
        a fault there is the nightly's to find. A model's pull request
        edits rest_handler.cpp often, for its own model's requests (a family
        check, its image input), which chat and api test on the stand-in and
        the touched families' models.

        A model's wiring (model_wiring, add_wiring) unconfines nothing: its
        families count as touched, as their own files' do. A speech family's
        unconfines as speech code ("speech": the server panel and the whole
        ASR set). A registry or link-list edit model_wiring does not read as
        a model's wiring (it fails closed) keeps its path's rules: code no
        family owns ("shared"), so beside the families the pull request
        touches it runs the stand-in, as minja.hpp would. Beside a family
        speech code serves that the change touches, it may be that family's
        wiring, so it also counts as speech code (add_unread_wiring): the
        server panel and the whole ASR set, as the wiring read would give,
        never less."""
        return (self.unconfined_kinds == {"shared"} and "http" not in self.panel_kinds
                and not self.devkit_everything and not self.asr_full and self.touches_families())

    def families_only(self) -> bool:
        """families_only (see the docstring): a pull request whose product
        tests need only the touched families and required models: its
        product files (when any runs a suite) are all confined to their
        families, and a dev-kit change rebuilds some engines, not every one
        (devkit-stage then names the families the staged engines serve).

        Engine code counts as confined though flm links every engine into one
        process: devkit_symbol_clash.py catches shared symbols, but not every
        process-wide effect (a frontend's static registrations, NPU resources
        one engine takes from another, Windows-only behaviour). Those surface
        in the nightly's full tier, the only run that tests every family
        whatever changed: the merge queue selects as the pull request does
        (pr_selection), and a push to main the queue tested runs no NPU test.
        A push the queue did not test (a bypass) runs the whole tier on
        Linux, but on Windows it skips each NPU test job its pull request's
        last NPU run passed on the same tree (build-and-test.yml's carried
        push), so Windows-only behaviour beyond the pull request's selection
        reaches Windows in the nightly alone, whose Windows reach is chat on
        every model, every api case on 2 models and the core and os cases on
        7 more (npu_test suites/api.py), pressure on 2 chat models a night
        from a weekday rotation of 12 (npu_test plan.py), and its nightly
        net's models from the pushes since the last nightly, which take
        those 2 pressure slots first, but for Sunday's soak (see the
        docstring).

        So does a new model's wiring (model_wiring): its registrations and
        #includes in the frontend and backend registries and its library in
        the engine link list reach the families whose lines changed (a
        registration that takes another family's name reaches that family,
        and a family registered twice throws when the registry is built).
        What such a line does beyond them goes untested on the pull request:
        code a registration runs when the registry is built, which every
        process does (its factory and traits arguments), what an added
        #include's macros, inline definitions and static initializers do to
        the rest of the file, and link order and symbol interposition between
        engine libraries (devkit_check's -Bsymbolic-functions rule and
        devkit_symbol_clash.py cover part of that, on the engines a model
        pull request builds). Comment-only Python and dev-kit build timings
        (drop_unchanged) count as no change. Both on a pull request and its
        merge queue entry (pr_selection) only: the nightly's full tier is
        their net."""
        product = self.run_tests and self.suites is not None
        return (self.pr_selection() and self.unconfined is None and not self.devkit_everything
                and (product or (not self.run_tests and bool(self.devkit_families)))
                and self.touches_families())

    def touches_families(self) -> bool:
        """Whether the change touches a model family: in full (families),
        through code every model of it runs (frontend_families,
        code_families), its kernels (kernel_models), a new model or a
        dev-kit engine staged for it (devkit_families)."""
        return bool(self.families or self.frontend_families or self.code_families or self.kernel_models
                    or self.new_models or self.devkit_families)
    reasons: list = field(default_factory=list)
    # How the change moves the derived engine and frontend tables, base ->
    # head (family_table_changes), which main reports: in no output, and
    # nothing here decides by it.
    table_changes: list = field(default_factory=list)

    def kernel_families(self) -> set:
        """The families of the models whose kernels changed (kernel_models)."""
        return set(self.kernel_models.values())

    def full_families(self) -> set:
        """families (see the docstring): those the pr tier tests every model
        of. Off a pull request and its merge queue entry (pr_selection) the
        families code or kernels reach too, so a push to main, the nightly
        or a dispatch still tests each of their models."""
        if self.pr_selection():
            return set(self.families)
        return self.families | self.frontend_families | self.code_families | self.kernel_families()

    def one_model_families(self) -> set:
        """one_model_families (see the docstring): on a pull request and its
        merge queue entry (pr_selection), the families only code every model
        of theirs runs reaches (a frontend, an engine), one model of each."""
        if not self.pr_selection():
            return set()
        return (self.frontend_families | self.code_families) - self.families

    def kernel_models_value(self) -> str:
        """kernel_models (see the docstring): on a pull request and its merge
        queue entry (pr_selection), the models kernel_selection picks, which
        npu_test plan.py requires as they are."""
        return ",".join(sorted(self.kernel_selection()[0]))

    def kernel_selection(self) -> tuple[dict, dict]:
        """(kernel model -> the changed kernel outputs it is picked for,
        output -> the model the run tests anyway that loads it), on a pull
        request and its merge queue entry (pr_selection); empty otherwise.
        The models the run tests anyway are a family's in families and the
        new models; an output none of them loads gets the smallest model
        that loads it among the reached ones (kernel_models bar a family in
        families: pick_kernel_models). With an output that could not be
        mapped (kernel_outputs None), one model per family of those reached
        that a runner runs (one_kernel_model_per_family), for no output in
        particular."""
        if not self.pr_selection():
            return {}, {}
        reached = {m: family for m, family in self.kernel_models.items() if family not in self.families}
        if self.kernel_outputs is None:
            runs = {m: family for m, family in reached.items() if self.kernel_sizes.get(m, (0, 0, True))[2]}
            sizes = {m: s[1] for m, s in self.kernel_sizes.items()}
            return {m: [] for m in one_kernel_model_per_family(runs, sizes)}, {}
        tested = set(self.new_models) | {m for loaders in self.kernel_outputs.values()
                                         for m, family in loaders.items() if family in self.families}
        outputs = {output: [m for m in loaders if m in reached or m in tested]
                   for output, loaders in self.kernel_outputs.items()}
        return pick_kernel_models(outputs, tested, {m: s[0] for m, s in self.kernel_sizes.items()})

    def unloaded_kernels(self) -> list:
        """The changed kernel outputs a pull request or a merge queue entry
        (pr_selection) runs on no model: mapped (kernel_outputs), but loaded
        by no model a runner runs, so kernel_selection neither picks a model
        for them nor finds one the run tests anyway; empty otherwise (main's
        reason line)."""
        if not self.pr_selection() or not self.kernel_outputs:
            return []
        picks, covered = self.kernel_selection()
        return sorted(set(self.kernel_outputs) - set(covered) - {o for outs in picks.values() for o in outs})

    def pr_selection(self) -> bool:
        """Whether the run selects its tests as a pull request's: a pull
        request's own run, or its merge queue entry's (merge_group), which
        selects exactly what the pull request's run of the same change does
        (families, one_model_families, families_only, panel, and the content
        rules, model_wiring and drop_unchanged), so the queue tests what the
        pull request tested, on the tree main will have. Every other event
        keeps the whole tier. The nightly's full tier is then the only run
        that tests every family whatever changed: a push to main the queue
        tested runs no NPU test job, and one it did not (a bypass) the whole
        pr tier, on Linux always and on Windows in each NPU test job its pull
        request's last NPU run did not pass on the same tree (the carried
        push of build-and-test.yml skips the others; the nightly net of the
        module docstring is what Windows then gets of the rest). Only a pull
        request may test main's packages (builds); the dev-kit staging,
        benches and swap checks are build-and-test.yml's, for a pull request
        alone."""
        return self.pull_request or self.merge_group

    def keep_swap(self, swap: str, since: "Decision") -> None:
        """A swap commit is in the pull request and nothing a dev-kit build
        reads changed after it (since: the decision for the files changed
        since then stages nothing): the committed binaries are what its run
        tested, so nothing is staged again; the product tests test them.
        The dev-kit areas are those of the later changes alone."""
        self.devkit_areas = set(since.devkit_areas)
        self.source_areas = set()
        self.devkit_families = set()
        self.devkit_build = None
        self.devkit_ci = list(since.devkit_ci)
        self.devkit_smoke = since.devkit_smoke
        self.bench_source = None
        self.bench_selection = None
        self.xclbin_compare_only = since.xclbin_compare_only
        self.reasons.append(f"swap commit {swap[:10]} brought in this pull request's dev-kit binaries and no "
                            "dev-kit source changed since (devkit_swap.py check verifies it): nothing staged "
                            "again; the product tests test the committed files")

    def skip_for_swap(self, carried: str = "") -> None:
        """A verified swap commit: the run that tested its parent built and
        NPU-tested exactly these binaries, so nothing is built or tested
        again; only devkit-static (the catalog check) runs. carried: the head
        is no swap commit but carries the verdict of that one (devkit_swap.py
        verify --carry: nothing it changed since needs a test)."""
        self.swap_verified = True
        self.swap_carried = carried
        self.run_tests = False
        self.suites = set()
        self.families = set()
        self.frontend_families = set()
        self.code_families = set()
        self.kernel_models = {}
        self.kernel_outputs = {}
        self.kernel_sizes = {}
        self.hipep = False
        self.source_build = False
        self.new_models = []
        self.gpu_models = set()
        self.gpu_edit_families = set()
        self.gpu_path_families = set()
        self.devkit_areas = set()
        self.source_areas = set()
        self.devkit_families = set()
        self.devkit_build = None
        self.devkit_ci = []
        self.devkit_smoke = False
        self.bench_source = None
        self.bench_selection = None
        self.xclbin_compare_only = False
        self.devkit_catalog = True
        self.deb = False
        self.msi = False
        self.api_modules = []
        self.edited_models = set()
        if carried:
            self.reasons.append(f"verified dev-kit swap, carried from swap {carried[:10]}: the head is no swap commit, "
                                "but nothing it changed since needs a test (devkit_swap.py verify --carry): no "
                                "product build, NPU test, dev-kit build, staging or bench; devkit-static only")
            return
        self.reasons.append("the head is a verified dev-kit swap commit (devkit_swap.py verify): no product "
                            "build, NPU test, dev-kit build, staging or bench; devkit-static only")

    def all_suites(self, path: str, why: str = "") -> None:
        if self.suites is not None:
            why = f" ({why})" if why else ""
            self.reasons.append(f"{path}{why} is not scoped to particular suites: running them all")
        self.suites = None

    def add_suites(self, names: set) -> None:
        if self.suites is not None:
            self.suites |= names

    def add_new_downloads(self, path: str, npu: list, gpu: list,
                          catalog: Optional[dict] = None) -> None:
        """Models with new weights, tested whatever their size; each NPU one
        in every suite of its kind (model_suites), not just its family's."""
        self.new_models = sorted(set(self.new_models) | set(npu))
        self.gpu_models |= set(gpu)
        if npu or gpu:
            self.reasons.append(f"{path}: new weights, tested whatever their size: "
                                + ", ".join(npu + gpu))
        suites = set()
        for mid in npu:
            if catalog and mid in catalog:
                suites |= model_suites(catalog[mid])
        if suites:
            self.add_suites(suites)

    def reach_hipep(self, reason: str, full: bool = False) -> None:
        """Test Windows HIPEP runs; full: the whole GPU panel on every event
        (hipep_full), for a reach not known file by file."""
        self.hipep = True
        self.hipep_full = self.hipep_full or full
        self.reasons.append(reason)

    def hipep_families(self) -> set:
        """hipep_families (see the docstring): the families Test Windows
        HIPEP treats as touched."""
        return self.gpu_path_families | self.gpu_edit_families

    def hipep_smoke(self) -> str:
        """hipep_smoke (see the docstring): the models Test Windows HIPEP
        tests on a pull request, a merge queue entry or a push, the smoke
        model first, then the smallest oga-hipep model of each touched
        family (gpu_smallest); its required models (hipep_models) come on
        top. Empty for the whole GPU panel: an unknown reach (hipep_full),
        and the nightly and dispatches, which test the large models on the
        machines that hold them."""
        if not ((self.pull_request or self.merge_group or self.push) and self.runs_hipep()) \
                or self.hipep_full:
            return ""
        models = [HIPEP_SMOKE_MODEL]
        for family in sorted(self.hipep_families()):
            pick = self.gpu_smallest.get(family)
            # A pick with new weights is required (hipep_models) on the kinds
            # that take them, not pulled again on the shared runners.
            if pick and pick not in models and pick not in self.gpu_models:
                models.append(pick)
        return ",".join(models)

    def hipep_core_only(self) -> str:
        """hipep_core_only (see the docstring): the smoke model when it stands
        in for shared code alone: not for a touched family (that family's
        smallest model would be it), a model with new weights, the
        oga-hipep backend itself (gpu_backend_code), whose variant cases
        (test_connections' cancel paths) run on no other model, or the
        tests of its suites (gpu_suite_change): the pull request that
        changes a case runs it."""
        if not self.hipep_smoke() or self.gpu_backend_code or self.gpu_suite_change:
            return ""
        touched = {self.gpu_smallest.get(family) for family in self.hipep_families()}
        return "" if HIPEP_SMOKE_MODEL in touched | set(self.gpu_models) else HIPEP_SMOKE_MODEL

    def runs_hipep(self) -> bool:
        # Not every suite running: that is any shared NPU code too.
        return self.run_tests and self.hipep

    def devkit_value(self) -> str:
        return ",".join(area for area, _ in DEVKIT_AREAS if area in self.devkit_areas)

    def engines_value(self) -> str:
        """devkit_engines (see the docstring)."""
        if "dll" not in self.devkit_areas:
            return ""
        if self.devkit_smoke:
            return "smoke"
        if self.devkit_build is None or not self.devkit_families:
            return "all"
        return ",".join(sorted(self.devkit_build))

    def devkit_stage(self) -> bool:
        """Whether a pull request's run stages dev-kit files into its product
        builds (see devkit_stage in the docstring): the change touches a
        dev-kit engine's families, or kernel source (which kernels, and so
        which models, the xclbin build decides).

        Accepted cost: any such xclbin change counts, before the kernel plan
        is known, so one that rebuilds no catalog model's kernel (an
        unassigned build unit) still makes the product builds wait for the
        kernel build and asks an untrusted pull request for npu-approve;
        the staging then stages nothing and the product jobs run as for any
        other change. Narrowing it would mean running the kernel plan
        (devkit_xclbin_plan.py) here. SmolVLA's kernels
        (DEVKIT_XCLBIN_UNSTAGED) and the files no bitstream build reads
        (XCLBIN_NO_BITSTREAM) are not counted."""
        return (bool(self.devkit_families and "dll" in self.devkit_areas)
                or "xclbin" in self.source_areas)

    def bench_source_changed(self) -> bool:
        """Engine or kernel source changed and the run stages it into the
        portable packages (devkit_stage): what the nightly benches look for
        since their baseline (devkit_bench_source). An engine serving no
        catalog family (qwen3_5_omni) is source but builds nothing to bench."""
        return self.bench_source is not None and self.devkit_stage()

    def bench_models(self) -> Optional[list]:
        """The models devkit_bench_select.py picked, in bench order and
        uncapped; None when it was not asked or could not tell."""
        sel = self.bench_selection
        return list(sel.bench) if sel is not None and sel.known else None

    def bench(self) -> bool:
        """Whether Build and Test runs the dev-kit benches (its devkit-bench
        job, devkit-bench.yml) on a pull request: devkit_bench_select.py
        picked a model (from a model's own engine code, headers or kernels,
        or a tag added to engines.json, kernel_assignment.json or the NPU
        catalog). Shared code alone picks none; nor does a selection that
        could not be made (bench_shared: the nightly covers it)."""
        return bool(self.bench_models())

    def bench_shared(self) -> bool:
        """devkit_bench_shared: the selection found shared dev-kit code or
        kernels, or could not be made while engine or kernel source
        changed."""
        sel = self.bench_selection
        if sel is None:
            return False
        return bool(sel.shared) if sel.known else self.bench_source_changed()

    def summary(self) -> str:
        text = self._summary()
        if self.test_models is not None and not self.swap_verified:
            added = self.models_added()
            text += (f"; Test models line: {len(self.test_models)} model(s) listed"
                     + (f", {len(added)} added for their new weights" if added else "")
                     + ": the test jobs test those alone (test_models)")
        return text

    def _summary(self) -> str:
        if self.swap_verified and self.swap_carried:
            return (f"verified dev-kit swap, carried from swap {self.swap_carried[:10]}: builds and NPU tests "
                    "skipped; devkit-static runs")
        if self.swap_verified:
            return "verified dev-kit swap commit: builds and NPU tests skipped; devkit-static runs"
        devkit = f"; dev kit: {self.devkit_value().replace(',', ', ')}" if self.devkit_areas else ""
        if self.devkit_smoke and "dll" in self.devkit_areas:
            devkit += " (smoke build for the dev-kit CI)"
        if self.devkit_families:
            devkit += f" (engine families: {len(self.devkit_families)})"
        if self.xclbin_compare_only:
            devkit += " (shipped kernels rebuilt to compare)"
        if self.devkit_stage():
            devkit += "; dev-kit files staged into the product builds"
        if self.bench():
            models = self.bench_models()
            devkit += f"; dev-kit benches run ({len(models)} models)" if models else "; dev-kit benches run"
        elif self.bench_source_changed():
            sel = self.bench_selection
            devkit += ("; no dev-kit bench (no model's own code changed)" if sel is None or sel.known
                       else "; no dev-kit bench (the models could not be picked: the nightly benches it)")
        if self.devkit_catalog and not self.devkit_areas:
            devkit += "; dev-kit catalog check runs"
        if not self.run_tests:
            if self.devkit_areas:
                what = ("portable packages built with the dev-kit files staged, NPU-tested for them"
                        if self.devkit_stage() else "product builds and NPU tests skipped")
                return f"flm-dev-kit only: {what}{devkit}"
            if self.image_only:
                return "kernel build image only (devkit-aie-image.yml): NPU tests and dev-kit jobs skipped"
            if self.bench_ci and self.outside:
                return ("bench CI and files Build and Test does not use: NPU tests, HIPEP, "
                        "dev-kit jobs and benches skipped")
            if self.bench_ci:
                return ("bench CI only (devkit-bench.yml, called for engine or kernel source only): "
                        "NPU tests, dev-kit jobs and benches skipped")
            if self.outside:
                return ("files Build and Test does not use (other workflows, CPU tests, scan configs, "
                        "developer scripts): NPU tests, HIPEP and dev-kit jobs skipped")
            if self.inert:
                what = ([f"{MODEL_INFO} records no download reads"] if MODEL_INFO in self.inert else []) + (
                    ["comment-only Python or dev-kit build timings"] if set(self.inert) - {MODEL_INFO} else [])
                return f"{', '.join(what)}, or documentation: NPU tests skipped" + devkit
            return "documentation only: NPU tests skipped" + devkit
        return self._product_summary() + devkit

    def _product_summary(self) -> str:
        hipep = "HIPEP: " + ("runs" if self.runs_hipep() else "skipped")
        if self.suites_value() == "none":
            if self.build_only and not self.runs_hipep():
                if self.devkit_stage():
                    return ("packaging only: packages build with the dev-kit files staged, "
                            "NPU-tested for them; HIPEP skipped")
                return "packaging only: packages build, NPU tests and HIPEP skipped"
            return f"oga-hipep only: NPU tests skipped; {hipep}"
        parts = ["NPU tests run"]
        parts.append("families in full: " + (", ".join(sorted(self.full_families())) or "none"))
        if self.one_model_families():
            parts.append("one model each (reached through code): " + ", ".join(sorted(self.one_model_families())))
        if self.kernel_models_value():
            what = ("one per family of the models that load them" if self.kernel_outputs is None
                    else "the smallest that loads each one no model it tests anyway loads")
            parts.append(f"changed kernels tested on ({what}): " + self.kernel_models_value().replace(",", ", "))
        parts.append("ASR: whole set" if self.asr_full else "ASR: pr subset")
        parts.append("suites: " + self.suites_value().replace(",", ", "))
        if self.new_models:
            parts.append("new models: " + ", ".join(self.new_models))
        parts.append(hipep)
        parts.append("models-from-source and extension jobs: " + ("run" if self.source_build else "skipped"))
        if self.gpu_models:
            parts.append("GPU models with new weights: " + ", ".join(sorted(self.gpu_models)))
        if self.gpu_edit_families:
            parts.append("GPU families edited: " + ", ".join(sorted(self.gpu_edit_families)))
        return "; ".join(parts)

    def builds(self) -> bool:
        """build: false only on a pull request none of whose changed files a
        product package is built from (binary, judged by main's copy in
        Build and Test: add_binary), and that runs neither the
        models-from-source builds (the extension builds take this run's
        portable packages) nor a .deb, MSI or dev-kit staging of its own
        (each implies a build input, and is kept here in case a rule
        changes): its packages would be built from the same inputs as main's
        (only the version string, from git describe, names main's commit), so its test
        jobs may test main's instead (build-and-test.yml reuse). Unknown or
        no changed files, and every other event, build."""
        return not (self.pull_request and self.binary == [] and not self.source_build
                    and not self.deb and not self.msi and not self.devkit_stage())

    def bench_models_value(self) -> str:
        """devkit_bench_models: a JSON list when the benches run on the
        selection, else empty (no bench, or the selection is unknown)."""
        models = self.bench_models()
        if not self.bench() or models is None:
            return ""
        return json.dumps(models, separators=(",", ":"))

    def suites_value(self) -> str:
        if self.suites is None:
            return "all"
        if not self.suites:
            return "none" if self.hipep or self.build_only else "all"
        return ",".join(s for s in SUITES if s in self.suites)

    def models_added(self) -> list:
        """With a Test models line, the models the change adds or gives new
        weights (new_models, then the oga-hipep ones, gpu_models) that the
        line does not name: added to it, so new weights never go untested."""
        if self.test_models is None:
            return []
        listed = set(self.test_models)
        return [m for m in [*self.new_models, *sorted(self.gpu_models)] if m not in listed]

    def models_npu(self) -> list:
        """test_models (see the docstring): the line's NPU models, then the
        NPU models the change adds or gives new weights (new_models)."""
        if self.test_models is None:
            return []
        listed = [m for m in self.test_models if m not in self.test_gpu]
        return listed + [m for m in self.new_models if m not in listed]

    def models_line(self) -> list:
        """test_models_list: the line's models in its order, each it marks
        "(full api)" followed by FULL_API_MARK (marked)."""
        return marked(self.test_models or (), self.test_full_api)

    def models_api(self) -> list:
        """test_models_api: models_npu, each that keeps the whole api
        contract wherever it stands (models_full_api) followed by
        FULL_API_MARK; none with the cap off (api_line_cap), so the XRT
        jobs run the whole contract on every model, as without it."""
        return marked(self.models_npu(), self.models_full_api()) if self.api_line_cap else []

    def models_full_api(self) -> list:
        """The models that keep the whole api contract wherever they stand
        on a Test models line (test_models_api's marks, line_api_table):
        those it marks "(full api)", those the change adds or gives new
        weights (new_models), and those whose catalog entries it edits
        (edited_models), whose fields (tools, thinking, vision, context)
        are what the api suite checks."""
        return [*self.test_full_api, *self.new_models, *sorted(self.edited_models)]

    def models_hipep(self) -> list:
        """test_models_hipep: the line's oga-hipep models, then those the
        change adds or gives new weights (gpu_models, hipep_models)."""
        if self.test_models is None:
            return []
        return list(self.test_gpu) + [m for m in sorted(self.gpu_models) if m not in self.test_gpu]

    def models_source(self) -> list:
        """test_models_source: the models-from-source jobs' own models
        (SOURCE_TEST_MODELS) that the line names."""
        return [m for m in self.test_models or () if m in SOURCE_TEST_MODELS]

    def models_bench(self) -> list:
        """test_models_bench: with a line, the dev-kit benches' picks
        (bench_models, in bench order) among the models the NPU test jobs
        test (models_npu); none when the benches do not run."""
        if self.test_models is None or not self.bench():
            return []
        tested = set(self.models_npu())
        return [m for m in self.bench_models() or () if m in tested]

    def outputs(self) -> dict[str, str]:
        npu = {} if self.npu is None else {"npu": str(self.npu).lower()}
        bench = self.models_bench()
        return {**npu, "run_tests": str(self.run_tests).lower(),
                "families": ",".join(sorted(self.full_families())),
                "one_model_families": ",".join(sorted(self.one_model_families())),
                "kernel_models": self.kernel_models_value(),
                "asr_full": str(self.asr_full).lower(),
                "switch_arrival_canary": str(self.switch_arrival_canary).lower(),
                # No product suite when no product code changed, even if the
                # portable packages build with staged dev-kit files (whose
                # own selection devkit_stage.py adds).
                "suites": self.suites_value() if self.run_tests else "none",
                "hipep": str(self.runs_hipep()).lower(),
                "source": str(self.run_tests and self.source_build).lower(),
                "new_models": ",".join(self.new_models),
                "hipep_models": ",".join(sorted(self.gpu_models)),
                "hipep_smoke": self.hipep_smoke(),
                "hipep_core_only": self.hipep_core_only(),
                "hipep_families": ",".join(sorted(self.hipep_families())),
                "devkit": str(bool(self.devkit_areas)).lower(),
                "devkit_catalog": str(self.devkit_catalog).lower(),
                "devkit_areas": self.devkit_value(),
                "devkit_families": ",".join(sorted(self.devkit_families)),
                "devkit_runtimes": ",".join(self.devkit_runtimes),
                "devkit_engines": self.engines_value(),
                "devkit_stage": str(self.devkit_stage()).lower(),
                "devkit_bench": str(self.bench()).lower(),
                "devkit_bench_source": str(self.bench_source_changed()).lower(),
                "devkit_bench_models": self.bench_models_value(),
                "devkit_bench_shared": str(self.bench_shared()).lower(),
                "swap_verified": str(self.swap_verified).lower(),
                "swap_carried": self.swap_carried,
                "deb": str(self.deb).lower(),
                "msi": str(self.msi).lower(),
                "build": str(self.builds()).lower(),
                "api_modules": ",".join(self.api_modules),
                "families_only": str(self.families_only()).lower(),
                "panel": self.panel(),
                # The Test models line (see the docstring): empty without one,
                # so nothing changes for a run whose description has none.
                "test_models_list": ",".join(self.models_line()),
                "test_models": ",".join(self.models_npu()),
                "test_models_api": ",".join(self.models_api()),
                "test_models_hipep": ",".join(self.models_hipep()),
                "test_models_source": ",".join(self.models_source()),
                "test_models_bench": json.dumps(bench, separators=(",", ":")) if bench else "",
                "summary": self.summary()}


def load_catalog(text: Optional[str]) -> dict[str, dict]:
    """model id ("name:tag") -> entry, from model_list.json text."""
    if not text:
        return {}
    try:
        models = json.loads(text).get("models", {})
    except (ValueError, AttributeError):
        return {}
    return {f"{name}:{tag}": entry for name, tags in models.items()
            if isinstance(tags, dict) for tag, entry in tags.items() if isinstance(entry, dict)}


def family_of(entry: dict) -> str:
    details = entry.get("details")
    return details.get("family", "") if isinstance(details, dict) else ""


def runs_on_gpu(model_id: str, entry: Optional[dict] = None) -> bool:
    """Whether the oga-hipep backend, not an NPU one, runs this catalog entry.
    As in model_list::apply_support_filter, an entry's "backend" key overrides
    the backend its name implies."""
    backend = (entry or {}).get(GPU_BACKEND_KEY)
    if backend is not None:
        return backend == GPU_BACKEND
    return model_id.split(":", 1)[0].endswith(GPU_SUFFIX)


def gpu_families(catalog: dict[str, dict]) -> Optional[set]:
    """The families with a GPU entry, whose frontends drive the oga-hipep
    backend too; None without a catalog, when any frontend might be one."""
    if not catalog:
        return None
    return {family_of(e) for mid, e in catalog.items() if runs_on_gpu(mid, e)} - {""}


# The catalog flags that turn on a frontend path the smoke test should reach:
# of two entries of one size, the one with more of them is the family's pick
# (gpu_smallest_models), so a tie does not drop, say, tool calling. Top-level
# true fields (tools, positional_tool_results, vlm), the "reasoning" label,
# and details.think, where model_list.json keeps each.
GPU_FEATURE_KEYS = ("tools", "positional_tool_results", "vlm")


def gpu_features(entry: dict) -> int:
    """How many features an oga-hipep catalog entry turns on: each
    GPU_FEATURE_KEYS flag, and reasoning once, whether the "reasoning" label
    or details.think says so (most reasoning entries carry both)."""
    labels = entry.get("label") if isinstance(entry.get("label"), list) else []
    details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
    return (sum(1 for k in GPU_FEATURE_KEYS if entry.get(k) is True)
            + ("reasoning" in labels or details.get("think") is True))


def gpu_smallest_models(catalog: dict[str, dict]) -> dict:
    """Each family with an oga-hipep entry -> its smallest one, by catalog
    size (a missing size counts as 0), then the most features
    (gpu_features), then id: the model hipep_smoke adds for a touched
    family. ci_select.py calls it too."""
    best: dict = {}
    for mid, entry in (catalog or {}).items():
        family = family_of(entry)
        if not family or not runs_on_gpu(mid, entry):
            continue
        size = entry.get("size")
        features = gpu_features(entry)
        key = (float(size) if isinstance(size, (int, float)) and not isinstance(size, bool) else 0.0,
               -features, mid)
        if family not in best or key < best[family]:
            best[family] = key
    return {family: key[2] for family, key in best.items()}


def gpu_path_hit(path: str, hit: tuple, gpu_fams: Optional[set]) -> set:
    """The families with a GPU entry that a changed file reaches on the GPU
    path (hipep_families): a frontend (GPU_FRONTEND) or an oga-hipep file
    (GPU_ONLY) naming them. Not an engine library or header, kernels or
    engine tests: the oga-hipep backend loads none of them. ci_select.py
    calls it too."""
    if not (hit and hit[1]) or not (GPU_FRONTEND.match(path) or GPU_ONLY.match(path)):
        return set()
    return set(hit[1]) if gpu_fams is None else set(hit[1]) & gpu_fams


def catalog_diff(base: dict[str, dict], head: dict[str, dict]) -> tuple[set, list]:
    """Families with an NPU entry added, removed or edited between two catalogs,
    and the GPU entries that were. An entry is a GPU one only if it is on
    every side that has it."""
    fams, gpu = set(), []
    for mid in sorted(set(base) | set(head)):
        if base.get(mid) == head.get(mid):
            continue
        sides = [e for e in (base.get(mid), head.get(mid)) if e is not None]
        split_entry(mid, sides, fams, gpu)
    return fams - {""}, gpu


# The NPU the self-hosted test runners have. A new entry for another NPU only
# (a dev04 corelib entry) is one `flm list` leaves out there, so no runner can
# test it.
RUNNER_PLATFORMS = {"aie2p"}
# The fields that decide what an entry downloads: a change to any is weights
# no runner has yet. A raised flm_min_version marks a downloaded copy outdated
# (model_downloader.cpp), so flm pull fetches the files again; that and new
# model_info.json hashes are how republished weights ship.
# model_info_key points the entry at other hashes in model_info.json.
DOWNLOAD_FIELDS = ("name", "url", "file_url", "files", "flm_min_version", "model_info_key")


def split_downloads(ids: Iterable[str], head: dict[str, dict]) -> tuple[list, list]:
    """(NPU, GPU) ids of head catalog entries, NPU ones only if a runner's NPU
    can run them."""
    npu, gpu = [], []
    for mid in sorted(set(ids)):
        entry = head.get(mid)
        if entry is None:
            continue
        if runs_on_gpu(mid, entry):
            gpu.append(mid)
            continue
        platforms = entry.get("supported_platforms")
        if not platforms or RUNNER_PLATFORMS & set(platforms):
            npu.append(mid)
    return npu, gpu


def new_downloads(base: dict[str, dict], head: dict[str, dict]) -> tuple[list, list]:
    """(NPU, GPU) model ids whose weights no runner has yet: entries the head
    catalog adds, or whose download fields it changes."""
    return split_downloads(
        (mid for mid, entry in head.items()
         if base.get(mid) is None
         or any(base[mid].get(k) != entry.get(k) for k in DOWNLOAD_FIELDS)), head)


def moved_onto_gpu(base: dict[str, dict], head: dict[str, dict]) -> list:
    """Entries in both catalogs that only the head runs on the GPU: weights
    no HIPEP machine has tested, whatever their download fields."""
    return sorted(mid for mid, entry in head.items()
                  if mid in base and runs_on_gpu(mid, entry) and not runs_on_gpu(mid, base[mid]))


def split_entry(mid: str, sides: list, fams: set, gpu: list) -> None:
    """Files one changed entry: under GPU entries if it is on the GPU on any
    side (Test Windows HIPEP runs it), and under its NPU family unless it is
    on the GPU on every side."""
    on_gpu = [runs_on_gpu(mid, e) for e in sides]
    if any(on_gpu):
        gpu.append(mid)
    if not all(on_gpu):
        fams.update(family_of(e) for e in sides if e)


def catalog_fields_diff(base_text: str, head_text: str) -> list[str]:
    """The top-level fields of two model_list.json texts, other than models,
    that differ. Every model reads them: model_path is the folder of all."""
    base, head = json.loads(base_text), json.loads(head_text)
    return sorted(k for k in base.keys() | head.keys() if k != "models" and base.get(k) != head.get(k))


def download_records(records, files) -> Optional[list]:
    """The records flm reads of one model_info.json record set, for an entry
    that downloads files: those of its files, in order. flm pull looks up the
    first record of each name in the entry's files and reads no other
    (model_downloader.cpp find_file_record), so a record of any other file
    (a model card's README.md, LICENSE, .gitattributes) changes nothing it
    does. None when that cannot be told: the set is not a list of records
    with a path each (the lookup fails on such a record before it reaches
    its file's), or files is not a list."""
    if not isinstance(records, list) or not isinstance(files, list):
        return None
    if not all(isinstance(r, dict) and isinstance(r.get("path"), str) for r in records):
        return None
    names = {f for f in files if isinstance(f, str)}
    return [r for r in records if r["path"] in names]


def download_views(entry: dict) -> list[dict]:
    """The ways flm pull can read a catalog entry's downloads: the entry, and
    the entry with its preferred_source applied (a JSON merge patch with its
    own url, files and model_info_key, which a pull tries first)."""
    views = [entry]
    if isinstance(entry.get("preferred_source"), dict):
        views.append({**entry, **entry["preferred_source"]})
    return views


def model_info_changes(base_text: Optional[str], head_text: Optional[str],
                       catalogs: Iterable[dict[str, dict]]) -> Optional[tuple[dict, set]]:
    """(hits, unused) between two model_info.json texts: the catalog entries
    (id -> its entries in catalogs) for which a record set they use changed
    in the records of the files they download (download_records, in each of
    their download_views), and the changed record sets no entry uses. Keys
    are model ids or a catalog entry's model_info_key. None when either text
    is not a JSON object."""
    try:
        base = json.loads(base_text) if base_text else {}
        head = json.loads(head_text) if head_text else {}
    except ValueError:
        return None
    if not isinstance(base, dict) or not isinstance(head, dict):
        return None
    keys = {k for k in set(base) | set(head) if base.get(k) != head.get(k)}

    def changed(key: str, files) -> bool:
        old, new = download_records(base.get(key), files), download_records(head.get(key), files)
        return old is None or new is None or old != new

    hits: dict[str, list] = {}
    used = set()
    for catalog in catalogs:
        for mid, entry in catalog.items():
            reads = [(key, view.get("files")) for view in download_views(entry)
                     for key in {mid, view.get("model_info_key")} & keys]
            used |= {key for key, _ in reads}
            if any(changed(key, files) for key, files in reads):
                hits.setdefault(mid, []).append(entry)
    return hits, keys - used


def model_info_diff(base_text: Optional[str], head_text: Optional[str],
                    catalogs: Iterable[dict[str, dict]]) -> Optional[tuple[set, list, list]]:
    """Families with an NPU entry whose downloaded files' model_info.json
    records changed (model_info_changes), the GPU entries whose ones did, and
    every catalog id whose ones did (new file hashes: weights no runner has).
    Keys are model ids or a catalog entry's model_info_key."""
    changed = model_info_changes(base_text, head_text, catalogs)
    if changed is None:
        return None
    fams, gpu = set(), []
    for mid, entries in sorted(changed[0].items()):
        split_entry(mid, entries, fams, gpu)
    return fams - {""}, gpu, sorted(changed[0])


def inert_model_info(git: Optional[Git], head_catalog_text: Optional[str]) -> bool:
    """Whether a change to src/model_info.json reaches no download: every
    record set it changes is one a catalog entry uses, and in none did the
    records of that entry's files change (model_info_changes). flm reads no
    other record, so a package behaves the same with either version: nothing
    is built or tested for the change. False without git or the head
    catalog, or when either side cannot be read."""
    if git is None or not head_catalog_text:
        return False
    changed = model_info_changes(git.show("base", MODEL_INFO), git.show("head", MODEL_INFO),
                                 [load_catalog(git.show("base", MODEL_LIST)), load_catalog(head_catalog_text)])
    return changed is not None and not changed[0] and not changed[1]


def drop_inert_model_info(d: Decision, files: list[str], git: Optional[Git],
                          head_catalog_text: Optional[str]) -> list[str]:
    """files without src/model_info.json when its change reaches no download
    (inert_model_info), which d then records (inert, and why); _decide and
    ci_select.py's call it before they classify the rest."""
    if MODEL_INFO not in files or not inert_model_info(git, head_catalog_text):
        return files
    d.inert = [MODEL_INFO]
    d.reasons.append(f"{MODEL_INFO}: only records of files no catalog entry downloads changed "
                     "(flm reads none of them): nothing built or tested for it")
    return [f for f in files if f != MODEL_INFO]


# Two kinds of change a pull request makes that leave what every build, test
# and dev-kit job runs the same, beside a new model's own files
# (drop_unchanged): a Python file's comments or formatting
# (comment_only_python: the same syntax tree and tokens), and the measured
# build seconds devkit_engine_seconds.json and devkit_xclbin_seconds.json
# hold (timing_table_edit), which a new engine or kernel build gains a row
# of: by the engine seconds devkit_engine_shards.py only splits an
# every-engine build into shards and picks a smoke build's engines (the
# fastest of each build), by the kernel seconds devkit_xclbin_plan.py only
# packs the kernel builds it planned into shards. As files they are dev-kit
# CI (DEVKIT_CI: every dev-kit area, a smoke build; ENGINE_BUILD_CI, the
# engine timings among it: every engine), shared code (every suite and the
# server panel), the harness or a test, so a comment edited in
# devkit_symbol_clash.py ran the whole tier and rebuilt every engine. On a
# pull request, with both sides readable, they count as no change for every
# NPU test, dev-kit and HIPEP decision (inert): nothing is built, tested or
# staged for them, and they unconfine nothing; the same in the pull
# request's merge queue entry (Decision.pr_selection). Every other event
# decides them as before, by the path: a push to main the queue did not test
# runs the NPU and HIPEP tiers whole, and the nightly every family. No merge
# queue run builds the dev kit (build-and-test.yml's devkit-engines* and
# devkit-xclbins* jobs), so for the dev kit their net is the push to main,
# whose dev-kit builds (devkit-engines-main, devkit-xclbins-main) these
# files select (every engine for the engine build CI, a smoke build for the
# rest of the dev-kit CI; the kernels the product ships), and the nightly,
# which builds every engine and kernel; before the merge, the CI unit
# tests, which run for every change but one of documentation alone or a
# verified swap commit's binaries (ci-checks runs on every run that is not
# cancelled; test_devkit_engine_shards.py and test_devkit_xclbin_plan.py
# plan shards from the seconds files themselves).
# The internal reference scan runs on every event too, and CPU Tests on
# every change but one of documentation or of CI files none of its jobs
# reads (cpu-tests.yml's paths filter), so a comment is still checked there. The
# packaging files (BUILD_ONLY: msi_smoke.py), which select no suite anyway,
# keep their rule.
ENGINE_SECONDS = ".github/script/ci/devkit_engine_seconds.json"
XCLBIN_SECONDS = ".github/script/ci/devkit_xclbin_seconds.json"
TIMING_TABLES = (ENGINE_SECONDS, XCLBIN_SECONDS)
# PEP 263's coding declaration, on a Python file's first or second line: a
# comment that decides how the file's bytes read (comment_only_python).
PY_CODING = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)")
# Python 3.12's tokenize reads an f-string as parts, 3.14's a t-string too
# (python_tokens); before them an f-string is one STRING token.
STRING_PART_START = {getattr(tokenize, name) for name in ("FSTRING_START", "TSTRING_START") if hasattr(tokenize, name)}
STRING_PART_END = {getattr(tokenize, name) for name in ("FSTRING_END", "TSTRING_END") if hasattr(tokenize, name)}
# A regular file's git modes (python_sides): no symlink, submodule or tree.
REGULAR_FILE_MODES = ("100644", "100755")
UTF8_BOM = b"\xef\xbb\xbf"


def python_tokens(text: str) -> list:
    """text's tokens as Python reads them (tokenize), but its comments and
    the line breaks a statement goes on over: the indentation by its
    structure alone (INDENT, DEDENT, NEWLINE), an f-string by its whole
    text, as Python before 3.12 reads it, and every other token by its exact
    text. Two sides whose syntax trees are the same can still differ in what
    an older Python reads apart, or not at all: quotes or brackets
    (f"{d['a']}" and f"{d["a"]}", which Python 3.12 alone reads; with
    (a as b): before 3.10), the spaces or a comment inside an f-string's
    braces (f"{x!r }", 3.12 alone). The changes job runs a newer Python than
    some NPU and HIPEP runners and dev-kit builds."""
    starts = [0] + [m.end() for m in re.finditer("\n", text)]

    def at(pos: tuple) -> int:
        return starts[pos[0] - 1] + pos[1]

    out, depth, opened = [], 0, (1, 0)
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type in STRING_PART_START:
            opened = tok.start if not depth else opened
            depth += 1
        elif tok.type in STRING_PART_END:
            depth -= 1
            if not depth:
                out.append((tokenize.STRING, text[at(opened):at(tok.end)]))
        elif depth or tok.type in (tokenize.COMMENT, tokenize.NL):
            continue
        else:
            structure = tok.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE, tokenize.ENDMARKER)
            out.append((tok.type, "" if structure else tok.string))
    return out


def python_change(base: bytes, head: bytes) -> Optional[str]:
    """Why the change between a .py file's two sides (their bytes as git
    stores them) is more than comments, blank lines and formatting, or None
    when it is no more: the same syntax tree (ast.dump; a docstring is in
    the tree, so its change counts) and the same tokens (python_tokens),
    each side read as Python reads a file (\\r\\n and \\r end a line). Fails
    closed (a reason) when a side is not UTF-8 text or does not parse, a byte
    order mark comes or goes, and for the comments that change how the file
    runs: its #! line, byte for byte (a carriage return before its newline
    is part of the interpreter's name to the kernel), and its coding
    declaration (PY_CODING)."""
    if base.startswith(UTF8_BOM) != head.startswith(UTF8_BOM):
        return "a byte order mark came or went"
    if (base.startswith(b"#!") or head.startswith(b"#!")) and base.split(b"\n", 1)[0] != head.split(b"\n", 1)[0]:
        return "its #! line changed, or its line ending"
    try:
        texts = [side.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n") for side in (base, head)]
    except UnicodeDecodeError:
        return "a side is not UTF-8 text"
    cookie = [[m.group(1) for m in map(PY_CODING.match, text.split("\n")[:2]) if m] for text in texts]
    if cookie[0] != cookie[1]:
        return "its coding declaration changed"
    try:
        # Quietly: a side's SyntaxWarning (an invalid escape) is its own
        # job's to report, not the changes job's.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if ast.dump(ast.parse(texts[0])) != ast.dump(ast.parse(texts[1])):
                return "its code changed"
        if python_tokens(texts[0]) != python_tokens(texts[1]):
            return "its code changed (quotes, brackets, an f-string's text: tokens its syntax tree does not show)"
    except (SyntaxError, ValueError, RecursionError, MemoryError, tokenize.TokenError):
        return "a side does not parse as Python"
    return None


def python_sides(git, paths: list[str]) -> dict:
    """path -> (base bytes, head bytes) for each of paths base...head
    modifies as a regular file of the same mode, else path -> why not (it is
    added or deleted, its mode or type changed, git does not show it
    changed or cannot give a side, no git): one git diff --raw for them all
    and one git cat-file --batch for their blobs (Git.raw_diff, Git.blobs)."""
    raw = git.raw_diff(paths) if hasattr(git, "raw_diff") and paths else None
    if raw is None:
        return {path: "a side cannot be read" for path in paths}
    out, want = {}, {}
    for path in paths:
        status, b_mode, h_mode, b_blob, h_blob = raw.get(path) or ("", "", "", "", "")
        if status != "M":
            out[path] = {"A": "it is added", "D": "it is deleted", "": "git shows no change to it"}.get(
                status, f"its type changed ({status})")
        elif b_mode != h_mode or b_mode not in REGULAR_FILE_MODES:
            out[path] = "its file mode changed, or it is no regular file"
        else:
            want[path] = (b_blob, h_blob)
    blobs = (git.blobs([blob for pair in want.values() for blob in pair]) if want else None) or {}
    for path, pair in want.items():
        sides = tuple(blobs.get(blob) for blob in pair)
        out[path] = sides if None not in sides else "a side cannot be read"
    return out


def comment_only_python(git, path: str) -> Optional[str]:
    """Why a changed .py file's change is more than comments, blank lines and
    formatting (python_change, both sides from git: python_sides), or None
    when it is no more."""
    side = python_sides(git, [path])[path] if git is not None else "a side cannot be read"
    return side if isinstance(side, str) else python_change(*side)


def is_seconds(value) -> bool:
    """A build time a timing table (TIMING_TABLES) can hold: a finite number
    of seconds, not negative (no JSON true or false)."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def timing_table_edit(base_text: Optional[str], head_text: Optional[str]) -> Optional[str]:
    """Why a change to a timing table (TIMING_TABLES) is more than an edit of
    its timings, or None when it is no more: both sides parse as JSON and
    have the same shape, and differ only in seconds (is_seconds) and in the
    keys of a map of seconds below the top (a runtime's "units" in
    devkit_engine_seconds.json: an engine added or removed; "builds" or
    "shared" in devkit_xclbin_seconds.json: a kernel build, or a family
    whose builds share a compile, which test_devkit_xclbin_plan.RealSeconds
    checks against the Makefiles in the CI unit tests, which run for any
    change to either). A new runtime, setup or tail key, an edited _doc, a
    value that is no longer seconds: a reason.
    devkit_engine_shards.py splits an every-engine build by the engine
    seconds, and picks a smoke build's engines by them (the fastest of each
    build); devkit_xclbin_plan.py packs the kernel builds it planned into
    shards by the kernel seconds. Nothing is built from them, so such an
    edit changes no engine, kernel, package or test, at most which engines
    a smoke build compiles and which shard builds a kernel."""
    if base_text is None or head_text is None:
        return "a side cannot be read"
    try:
        base, head = json.loads(base_text), json.loads(head_text)
    except ValueError:
        return "a side does not parse as JSON"

    def diff(b, h, where: str) -> Optional[str]:
        if isinstance(b, dict) and isinstance(h, dict):
            seconds_map = bool(where) and all(is_seconds(v) for v in (*b.values(), *h.values()))
            if set(b) != set(h) and not seconds_map:
                return f"keys added or removed at {where or 'the top'}"
            for key in sorted(set(b) & set(h)):
                why = diff(b[key], h[key], f"{where}/{key}")
                if why:
                    return why
            return None
        if is_seconds(b) and is_seconds(h):
            return None
        return None if type(b) is type(h) and b == h else f"{where or 'the top'} changed, and is no seconds"

    return diff(base, head, "")


def drop_unchanged(d: Decision, files: list[str], git) -> list[str]:
    """files without those whose change no package, test or dev-kit build
    reads on a pull request (see ENGINE_SECONDS): a timing-table edit of
    devkit_engine_seconds.json or devkit_xclbin_seconds.json (TIMING_TABLES)
    and comment-only Python, which d then records (inert, and why). Only for
    a pull request (_decide); without git every file stays."""
    if git is None:
        return files
    python = sorted({f for f in files if f.endswith(".py") and not is_non_code(f) and not BUILD_ONLY.match(f)})
    if hasattr(git, "prefetch"):
        git.prefetch(python + [f for f in files if f in TIMING_TABLES])
    sides = python_sides(git, python)
    keep = []
    for path in files:
        if path in TIMING_TABLES:
            what, builds = ("engine", "every-engine build") if path == ENGINE_SECONDS else ("kernel", "kernel build")
            why = timing_table_edit(git.show("base", path), git.show("head", path))
            if why is None:
                d.inert.append(path)
                d.reasons.append(f"{path}: only {what} build timings changed (timing_table_edit): on a pull "
                                 f"request no dev-kit area, {builds} or suite for it")
                continue
            d.reasons.append(f"{path}: more than {what} build timings changed ({why}): dev-kit CI as before")
        elif path in sides and not isinstance(sides[path], str) and python_change(*sides[path]) is None:
            d.inert.append(path)
            d.reasons.append(f"{path}: only comments or formatting changed (the same Python syntax tree and "
                             "tokens: comment_only_python): on a pull request nothing built, tested or staged "
                             "for it")
            continue
        keep.append(path)
    return keep


def add_catalog_change(d: Decision, path: str, fams: set, gpu: list,
                       catalog: dict[str, dict], neither: str) -> None:
    """A catalog file's changed entries: their NPU families in full, and Test
    Windows HIPEP for GPU entries, which tests one model of the family of
    each the head catalog still runs on the GPU (the entries with new
    weights are required on their own, through add_new_downloads). A change
    to neither is not scoped."""
    d.families |= fams
    if fams:
        d.add_suites(family_suites(fams, catalog))
    if not fams and not gpu:
        d.all_suites(path)
        d.tier_block = d.tier_block or path
    what = ", ".join(sorted(fams)) or ("no NPU family" if gpu else neither)
    if gpu:
        # Test Windows HIPEP tests the smallest model of each edited entry's
        # family (hipep_families, hipep_smoke).
        d.hipep = True
        edited = [mid for mid in gpu if mid in catalog and runs_on_gpu(mid, catalog[mid])]
        d.gpu_edit_families |= {family_of(catalog[mid]) for mid in edited} - {""}
        # An entry with no family has no family model to stand for it.
        d.gpu_models |= {mid for mid in edited if not family_of(catalog[mid])}
        what += (f"; {len(gpu)} oga-hipep entr{'y' if len(gpu) == 1 else 'ies'}, e.g. {gpu[0]},"
                 " which only Test Windows HIPEP runs")
    d.reasons.append(f"{path}: entries changed in {what}")


# C++ string and character literals, and comments (cpp_code).
CPP_SKIP = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.DOTALL)
# A class or struct definition: its name and its base clause, if any.
CPP_CLASS = re.compile(r"\b(?:class|struct)\s+(\w+)\s*(?:final\s*)?(?::([^{;]*))?\{")
# builtin_frontends.cpp: Register<Class>(registry, "family").
FRONTEND_REGISTRATION = re.compile(r'\bRegister\s*<\s*([\w:]+)\s*>\s*\(\s*\w+\s*,\s*"([^"\\]+)"\s*\)')
# Every Register<...> call in it, read by FRONTEND_REGISTRATION or not.
FRONTEND_REGISTER_CALL = re.compile(r"\bRegister\s*<")
# A quoted #include of a frontend header (FRONTEND_HEADER).
FRONTEND_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"AutoModel/modeling_(\w+)\.hpp"', re.MULTILINE)


def read_file(repo: Path, path: str) -> Optional[str]:
    """A repository file's text in repo's checkout, None if unreadable."""
    try:
        return (repo / path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def cpp_code(text: str) -> str:
    """C++ source with its backslash-newlines joined, as the compiler does
    first, and its comments blanked, string literals kept: a registration,
    class or #include in a comment is none. A backslash with spaces before
    the newline is left alone (registry_items fails closed on one:
    SPACED_SPLICE)."""
    text = re.sub(r"\\\r?\n", "", text)
    return CPP_SKIP.sub(lambda m: m.group(0) if m.group(0)[0] in "\"'" else " ", text)


def base_classes(clause: Optional[str]) -> list:
    """The classes a base clause names (": public A, private ns::B<T>": A, B)."""
    clause = clause or ""
    while True:
        bare = re.sub(r"<[^<>]*>", "", clause)
        if bare == clause:
            break
        clause = bare
    return [words[-1] for words in (re.findall(r"\w+", part) for part in clause.split(",")) if words]


def read_frontends(read) -> Optional[tuple]:
    """The frontend registry (see BUILTIN_FRONTENDS): (class -> the
    families builtin_frontends.cpp registers it for, frontend header name ->
    the classes it declares, class -> the classes declared with it as a
    base), from builtin_frontends.cpp and the modeling_<name>.hpp headers it
    includes, and they include; read: path -> text, or None. None when one
    of them cannot be read, or when builtin_frontends.cpp has a Register<...>
    call FRONTEND_REGISTRATION does not read (an extra argument, a templated
    class, a family named by a constant): its family would be left out of
    its frontend's with no sign, and a later change to that frontend would
    not test it."""
    text = read(BUILTIN_FRONTENDS)
    if text is None:
        return None
    code = cpp_code(text)
    registrations = FRONTEND_REGISTRATION.findall(code)
    if len(registrations) != len(FRONTEND_REGISTER_CALL.findall(code)):
        return None
    registered: dict = {}
    for cls, family in registrations:
        registered.setdefault(cls.rsplit("::", 1)[-1], set()).add(family)
    declared: dict = {}
    derived: dict = {}
    todo = FRONTEND_INCLUDE.findall(code)
    while todo:
        name = todo.pop()
        if name in declared:
            continue
        header = read(FRONTEND_HEADER.format(name))
        if header is None:
            return None
        header = cpp_code(header)
        todo += FRONTEND_INCLUDE.findall(header)
        declared[name] = []
        for cls, clause in CPP_CLASS.findall(header):
            declared[name].append(cls)
            for base in base_classes(clause):
                derived.setdefault(base, set()).add(cls)
    return registered, declared, derived


@lru_cache(maxsize=None)
def checkout_frontends(repo: Path = REPO_ROOT) -> Optional[tuple]:
    """read_frontends of repo's checkout."""
    return read_frontends(lambda path: read_file(repo, path))


@dataclass
class FamilyTables:
    """The name -> families tables engine_families reads (family_tables):
    engines for the engine libraries, headers and tests, frontends for the
    AutoModel sources, which fall back to engines. frontends is None when
    the frontend registry or the catalog cannot be read: every frontend
    source then belongs to no family."""
    engines: dict
    frontends: Optional[dict]

    def engine(self, name: str) -> Optional[tuple]:
        return self.engines.get(name)

    def frontend(self, name: str) -> Optional[tuple]:
        if self.frontends is None:
            return None
        return self.frontends[name] if name in self.frontends else self.engines.get(name)


def family_tables(engines: Optional[DevkitEngines], catalog: Optional[dict[str, dict]] = None,
                  git: Optional[Git] = None, repo: Optional[Path] = None, side: str = "head") -> FamilyTables:
    """engine_families' tables as derived (see BUILTIN_FRONTENDS), from
    engines (the head's engines.json, parsed; None when unreadable: no
    engine), catalog's families (the head catalog; empty or None: read as the
    registry is) and the frontend registry, read at git's head, else in
    repo's checkout (REPO_ROOT). side "base" reads them at git's base, and
    nowhere else. with_written_rows adds ENGINES and FRONTEND_FAMILIES."""
    root = repo or REPO_ROOT

    def read(path: str) -> Optional[str]:
        text = git.show(side, path) if git is not None else None
        return text if text is not None or side == "base" else read_file(root, path)

    known = {family_of(e) for e in (catalog or load_catalog(read(MODEL_LIST))).values()} - {""}

    def listed(fams: Iterable[str]) -> tuple:
        """fams the catalog lists, sorted (all of them without a catalog)."""
        return tuple(sorted(set(fams) & known if known else set(fams)))

    by_engine: dict = {}
    for name, entry in (engines.engines.items() if engines is not None else ()):
        name = name[:-4] if name.endswith("_npu") else name
        by_engine[name] = listed(set(by_engine.get(name, ())) | set(entry["families"]))
    for name, fams in ENGINE_NAMES.items():
        by_engine.setdefault(name, listed(fams))
    # The registry also names families no catalog entry has (qwen3.5-omni):
    # without the catalog to tell them apart, no frontend is known.
    registry = None
    if known:
        registry = checkout_frontends(root) if git is None else read_frontends(read)
    by_frontend = None
    if registry is not None:
        registered, declared, derived = registry

        def serves(classes: Iterable[str]) -> tuple:
            """The families of these classes and of every class derived from one."""
            seen, todo = set(), list(classes)
            while todo:
                cls = todo.pop()
                if cls not in seen:
                    seen.add(cls)
                    todo += derived.get(cls, ())
            return listed({f for cls in seen for f in registered.get(cls, ())})

        by_frontend = {name: serves(classes) for name, classes in declared.items()}
        for name, classes in FRONTEND_SOURCES.items():
            by_frontend[name] = listed(set(by_frontend.get(name, ())) | set(serves(classes)))
    return FamilyTables(by_engine, by_frontend)


def with_written_rows(tables: FamilyTables) -> FamilyTables:
    """tables with each row of ENGINES and FRONTEND_FAMILIES unioned in,
    where engine_families looked it up: a frontend in FRONTEND_FAMILIES,
    else in ENGINES, anything else in ENGINES (see ENGINES). A frontend
    registry that cannot be read (frontends None) stays unread: a row would
    narrow a frontend source from no family, every suite, to its own."""
    old = {name: fams for names, fams in ENGINES.items() for name in names}

    def union(a: Optional[tuple], b: Optional[tuple]) -> Optional[tuple]:
        return None if a is None and b is None else tuple(sorted(set(a or ()) | set(b or ())))

    engines = {name: union(tables.engine(name), old.get(name)) for name in set(tables.engines) | set(old)}
    if tables.frontends is None:
        return FamilyTables(engines, None)
    return FamilyTables(engines, {name: union(tables.frontend(name), FRONTEND_FAMILIES.get(name, old.get(name)))
                                  for name in set(tables.frontends) | set(FRONTEND_FAMILIES) | set(old)})


@lru_cache(maxsize=None)
def checkout_family_tables(repo: Path = REPO_ROOT) -> FamilyTables:
    """family_tables of repo's checkout, with_written_rows: what
    engine_families reads when given no tables."""
    return with_written_rows(family_tables(DevkitEngines.parse(read_file(repo, DEVKIT_ENGINES)), None, None, repo))


# What family_tables reads: a change to one can change what an engine's or
# a frontend's files test, which main reports (family_table_changes).
FAMILY_TABLE_INPUTS = re.compile(r"^(flm-dev-kit/FLM_DLL/engines\.json|src/model_list\.json"
                                 r"|src/common/AutoModel/builtin_frontends\.cpp"
                                 r"|src/include/AutoModel/modeling_\w+\.hpp)$")


def family_table_changes(git: Git, engines: Optional[DevkitEngines], catalog: dict[str, dict],
                         repo: Optional[Path] = None) -> list[tuple[str, bool]]:
    """How family_tables differ between base and head (engines: the head's
    engines.json; catalog: the head's): a (line, warn) pair per engine or
    frontend ("frontend modeling_gemma4e: +gemma4-moe", False), warn when the
    line takes a family away (a later change to those files no longer tests
    it), the entry is gone or a side's frontend registry cannot be read. The
    review a hand-written table row got, now that a new model adds none
    (report_table_changes)."""
    sides = (family_tables(DevkitEngines.parse(git.show("base", DEVKIT_ENGINES)),
                           load_catalog(git.show("base", MODEL_LIST)), git, repo, "base"),
             family_tables(engines, catalog, git, repo))
    out = []
    for what, (old, new) in (("engine ", [t.engines for t in sides]),
                             ("frontend modeling_", [t.frontends for t in sides])):
        if old is None or new is None:
            if old is not new:
                out.append((f"frontends: the frontend registry cannot be read at {'base' if old is None else 'head'} "
                            "(a header missing, a Register<> call that does not parse, or no catalog)", True))
            continue
        for name in sorted(set(old) | set(new)):
            was, now = old.get(name), new.get(name)
            if was == now:
                continue
            if now is None:
                change, warn = "gone", True
            elif was is None:
                change, warn = "new: " + (", ".join(now) or "no family"), False
            else:
                taken = [f for f in was if f not in now]
                change = ", ".join([f"+{f}" for f in now if f not in was] + [f"-{f}" for f in taken])
                warn = bool(taken)
            out.append((f"{what}{name}: {change}", warn))
    return out


# The title of family_table_changes' annotations and step summary section.
TABLE_CHANGES_TITLE = "Engine and frontend families (base -> head)"


def report_table_changes(changes: list, summary: Optional[str] = None) -> None:
    """Prints family_table_changes' (line, warn) pairs as annotations, a
    warning where warn is set, else a notice, and appends them to summary
    (the step summary file, when given) as a list: the review signal a
    model pull request's table rows and literal test edits gave, before
    family_tables derived the tables."""
    for line, warn in changes:
        data = line.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::{'warning' if warn else 'notice'} title={TABLE_CHANGES_TITLE}::{data}")
    if not (summary and changes):
        return
    text = (f"### {TABLE_CHANGES_TITLE}\n\n"
            "This change moves the families a later change to these engines' or frontends' files tests "
            "(changes.py family_tables, from engines.json, the frontend registry and the catalog). "
            "A family marked - is no longer tested by such a change.\n\n"
            + "".join(f"- `{line}`\n" for line, _ in changes) + "\n")
    try:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as exc:
        print(f"::warning::the step summary could not be written: {exc}")


def engine_families(path: str, xclbin_families: dict[str, set],
                    tables: Optional[FamilyTables] = None) -> Optional[tuple[str, tuple]]:
    """(why, families) for a path inside one engine's code, else None;
    tables are the head's family_tables (the checkout's when None)."""
    if tables is None:
        tables = checkout_family_tables()
    parts = path.split("/")
    if len(parts) < 3 or parts[0] != "src":
        return None
    top, sub = parts[1], parts[2]
    if top == "lib":
        # Prebuilt engines: src/lib/{xrt,hrx}/[lib]<engine>[_npu].{so,dll,lib}.
        # Anything else there is shared by every engine (the q4nx, gemm, mha,
        # dequant and lm_head units, libaiebu.a, aiebu_static.lib, runtime
        # libraries) or by the whole package (the Windows DLLs in src/lib):
        # no families, so every suite runs.
        if sub in ("xrt", "hrx") and len(parts) == 4:
            stem = parts[3].rsplit(".", 1)[0]
            if parts[3].endswith(".so") and stem.startswith("lib"):
                stem = stem[3:]
            name = stem[:-4] if stem.endswith("_npu") else stem
            fams = tables.engine(name)
            if fams is not None:
                return f"engine library {name}", fams
        return f"library {parts[-1]}, not one engine's", ()
    if top == "include" and sub == "models" and len(parts) >= 5:
        name, kind = parts[3], parts[4]
        if kind == "core" and name in CORE_FAMILIES:
            return f"{name} core backend", CORE_FAMILIES[name]
        fams = tables.engine(name)
        return None if fams is None else (f"engine headers {name}", fams)
    if top == "common" and sub == "models" and len(parts) >= 5 and parts[3] in CORE_FAMILIES:
        return f"{parts[3]} core backend", CORE_FAMILIES[parts[3]]
    if top in ("include", "common") and sub == "AutoModel" and len(parts) == 4:
        m = re.match(r"modeling_(\w+?)(_image|_audio)?\.(hpp|cpp)$", parts[3])
        fams = tables.frontend(m.group(1)) if m else None
        return None if fams is None else (f"frontend modeling_{m.group(1)}", fams)
    if top == "test" and len(parts) >= 4:
        name = sub[:-4] if sub.endswith("_npu") else sub
        if name.endswith("_core") and name[:-5] in CORE_FAMILIES:
            return f"{name} tests", CORE_FAMILIES[name[:-5]]
        fams = tables.engine(name)
        return None if fams is None else (f"{sub} tests", fams)
    if top == "xclbins":
        # src/xclbins/<folder>/**: the families of the catalog entries that
        # load their kernels from that folder (see xclbin_folders).
        fams = tuple(sorted(xclbin_families.get(sub, ()))) if len(parts) >= 4 else ()
        if fams:
            return f"xclbins {sub}", fams
        return (f"xclbins {sub}: no catalog entry loads this folder" if len(parts) >= 4
                else f"{sub}: at the top of src/xclbins, no model's folder"), ()
    return None


# A file under a kernel folder, src/xclbins/<folder>/ (engine_families'
# "xclbins" hit): group 1 is the folder.
XCLBIN_FOLDER = re.compile(r"^src/xclbins/([^/]+)/")


def add_family_hit(d: Decision, path: str, hit: tuple, frontend: Optional[bool] = None,
                   kernels: Optional[KernelIndex] = None) -> None:
    """The families one changed file reaches (hit: engine_families' or a
    SUBSYSTEMS (why, families)), by what reaches them. A frontend's
    (FRONTEND) go to d.frontend_families, any other code's (an engine's
    headers, library or tests, a core backend, a SUBSYSTEMS entry's code)
    to d.code_families: one model of each on a pull request or a merge queue
    entry (one_model_families). A kernel folder's (XCLBIN_FOLDER) reach the
    models that load it, which kernels (kernel_index of the changed files
    and the head catalog) names: d.kernel_models, and the file's output and
    the models that load it go to d.kernel_outputs (kernel_selection picks
    among them), or when the file cannot be mapped d.kernel_outputs becomes
    None (one model per family). TWO_DRAFTER_FAMILIES go to d.families,
    every model, whatever reaches them, and so does a kernel folder's family
    of which kernels names no model. frontend says which a file that is
    neither counts as (a model's wiring: Wiring.frontend). ci_select.py
    calls it too, so the two selectors draw the line alike."""
    frontend = bool(FRONTEND.match(path)) if frontend is None else frontend
    reached = set(hit[1])
    folder = XCLBIN_FOLDER.match(path)
    if folder:
        index = kernels or KernelIndex()
        models = {model: family for model, family in index.folder_models.get(folder.group(1), {}).items()
                  if family in reached - TWO_DRAFTER_FAMILIES}
        new = sorted(set(models) - set(d.kernel_models))
        d.kernel_models.update(models)
        mapped = index.outputs.get(path)
        d.kernel_sizes.update({m: index.sizes[m] for m in {*models, *(mapped[1] if mapped else ())}
                               if m in index.sizes})
        if mapped and d.kernel_outputs is not None:
            d.kernel_outputs.setdefault(mapped[0], {}).update(mapped[1])
        elif models and not mapped and d.kernel_outputs is not None:
            d.kernel_outputs = None
            d.reasons.append(f"{path}: {index.why.get(path, 'its kernels were not looked up')}: the changed kernels "
                             "run on one model per family of the models that load them, the smallest of each, not "
                             "output by output (kernel_models)")
        if new:
            what = f"kernel {mapped[0]}" if mapped else "kernels"
            d.reasons.append(f"{path}: {hit[0]} -> {', '.join(new)} ({what}: kernel_models picks among them on a "
                             "pull request or a merge queue entry)")
        one = set(models.values())
    else:
        one = reached - TWO_DRAFTER_FAMILIES
        known = d.frontend_families if frontend else d.code_families
        what = "frontend only" if frontend else "code every model of theirs runs"
        new = one - known
        if new:
            known |= new
            d.reasons.append(f"{path}: {hit[0]} -> {', '.join(sorted(new))} ({what}: one model of each on a pull "
                             "request or a merge queue entry)")
    new = reached - one - d.families
    if new:
        d.families |= new
        why = "two kinds of drafter" if new <= TWO_DRAFTER_FAMILIES else "no model known to load these kernels"
        d.reasons.append(f"{path}: {hit[0]} -> {', '.join(sorted(new))} ({why}: every model)")


def xclbin_folder(entry: dict) -> Optional[str]:
    """The folder under src/xclbins a catalog entry loads its kernels from.
    As AutoModel::_shared_initialize_model_state
    (src/common/AutoModel/automodel.cpp): its xclbin_folder when it is a
    non-empty string, on any entry, else its own name (model_list::
    resolve_source only defaults it for dependants); qwen3.8-dflash2 runs the
    kernels of Qwen3.8-27B-NPU2. None for neither."""
    own = entry.get("xclbin_folder")
    folder = own if isinstance(own, str) and own else entry.get("name")
    return folder if isinstance(folder, str) and folder else None


def xclbin_folders(head_catalog: dict[str, dict]) -> dict[str, set]:
    """xclbin folder under src/xclbins -> the families of the catalog entries
    that load it (xclbin_folder)."""
    out: dict[str, set] = {}
    for entry in head_catalog.values():
        folder = xclbin_folder(entry)
        if folder:
            out.setdefault(folder, set()).add(family_of(entry))
    return {k: v - {""} for k, v in out.items()}


def xclbin_folder_models(head_catalog: dict[str, dict]) -> dict[str, dict]:
    """xclbin folder under src/xclbins -> {model id: family} of the catalog
    entries with a family that load it (xclbin_folder; the models behind
    xclbin_folders' families): what a change to its kernels reaches
    (add_family_hit, kernel_models)."""
    out: dict[str, dict] = {}
    for model, entry in head_catalog.items():
        folder = xclbin_folder(entry)
        if folder and family_of(entry):
            out.setdefault(folder, {})[model] = family_of(entry)
    return out


# A changed kernel runs on one model that loads it (kernel_models). A kernel
# is a dev-kit build output: kernel_assignment.json names the artifact each
# model's slot (src/xclbins/<folder>/<slot>) holds (slot_outputs), and one
# artifact can sit in the folders of many models and families (the
# Qwen3.5-2B lm_head in qwen3.5:2b's, minicpm-v-4.7-moe:35b-a3b's and
# qwen3.6-moe:35b-a3b's). One model per family of the models that load a
# change's kernels loads the same output once per family that ships it, the
# largest families' too; one model per output, the smallest that loads it
# (kernel_loads), loads each once. The same rule picks the models for the
# kernels devkit_stage.py stages.

# The slots an engine loads only for a draft package (draft_model_path), by
# the family of the base model whose engine runs the folder. The base's
# kernel_assignment.json entry assigns them with the rest of its folder, and
# the draft package, an alias with no entry of its own, loads every slot
# the folder's entries assign, so without these the base, and an alias that
# is no draft package (qwen4-lowmem:35b-a3b, ornith1.5:9b), would count as
# loading the kernels only the draft package runs. kernel_loads reads them
# by every family of the engine that runs a model (engines.json:
# DevkitEngines.running_families), whatever the model's own family and
# whichever entry gives its folder: ornith1.5:9b, of a family of its own,
# runs the Qwen3.5-9B engine from qwen3.5:9b's folder, and so would a model
# of a family of its own with a folder of its own and an entry copied from
# qwen3.5:9b's (nemotron3.5-bolt:e4b's is gemma4-it:e4b's); and, all there
# is without engines.json, by the model's own family when its own entry
# gives its folder, else by those of the models whose entries do:
#   qwen3.5    qwen3_5vl_npu spec_load returns without a draft package,
#              before spec_make_verify loads verify.xclbin and
#              qwen3_5_verify.switches
#   qwen4      qwen4_moe_npu load_drafter, likewise: verify.xclbin
#   inkling-2  inkling2_npu load_drafter: dflash2.xclbin, and make_v8, which
#              the drafter's load and speculate_cycle call: verify.xclbin and
#              inkling2_verify.switches
#   lfm3       lfm3_npu load_dspark (lfm3_verify.cpp), called for a draft
#              package or a package holding dspark_weight.q4nx, which
#              lfm3:1.7b's does not: dspark.xclbin, lm_head_8.xclbin and
#              verify.xclbin
#   muse-glimmer1.5  muse_glimmer_npu spec_load returns without a draft
#              package, before spec_make_verify loads verify.xclbin and
#              muse_verify.switches
DRAFT_ONLY_SLOTS = {
    "qwen3.5": frozenset({"verify.xclbin", "qwen3_5_verify.switches"}),
    "qwen4": frozenset({"verify.xclbin"}),
    "inkling-2": frozenset({"dflash2.xclbin", "verify.xclbin", "inkling2_verify.switches"}),
    "lfm3": frozenset({"dspark.xclbin", "lm_head_8.xclbin", "verify.xclbin"}),
    "muse-glimmer1.5": frozenset({"verify.xclbin", "muse_verify.switches"}),
}
# The slots an engine loads only without a draft package, whose drafter
# replaces what they run, by the same family, read the same way:
# qwen3_8mtp_npu builds the MTP head (MTP_layer.xclbin) only when no DFlash2
# drafter is loaded, so qwen3.8-dflash2:27b does not load it (kernel_loads).
UNDRAFTED_SLOTS = {
    "qwen3.8-mtp": frozenset({"MTP_layer.xclbin"}),
}


def load_assignment(text: Optional[str]) -> Optional[dict]:
    """kernel_assignment.json's models (model id -> {"folder", "kernels":
    {slot: artifact}}) from its text; None when it is no JSON object with a
    "models" object."""
    try:
        data = json.loads(text) if text else None
    except ValueError:
        return None
    models = data.get("models") if isinstance(data, dict) else None
    return models if isinstance(models, dict) else None


def assigned_slots(entry: object) -> Optional[tuple]:
    """(folder, {slot: artifact}) of a kernel_assignment.json entry; None for
    one of another shape (devkit_check.py reports it)."""
    if not isinstance(entry, dict) or not isinstance(entry.get("folder"), str):
        return None
    kernels = entry.get("kernels") or {}
    if not isinstance(kernels, dict):
        return None
    return entry["folder"], {slot: art for slot, art in kernels.items() if isinstance(art, str)}


def slot_outputs(assignment: dict) -> dict[str, set]:
    """src/xclbins/<folder>/<slot> -> the dev-kit build outputs the
    assignment puts there: one, unless two entries of the folder disagree,
    which devkit_assemble_xclbins.py refuses. An output is the slot's
    artifact, or for an artifact the assignment puts in slots of several
    names, "<artifact>/<slot>": devkit_assemble_xclbins.py fills a slot with
    the artifact's file of the slot's name, else its only one, so a unit of
    several designs fills each slot with its own (parakeet_tdt/dec_loop's
    artifact holds v2's dec_loop.xclbin and dec_loop_e.xclbin and v3's
    dec_loop_v3.xclbin: three outputs)."""
    entries = list(filter(None, map(assigned_slots, assignment.values())))
    names: dict[str, set] = {}
    for _, slots in entries:
        for slot, artifact in slots.items():
            names.setdefault(artifact, set()).add(slot)
    out: dict[str, set] = {}
    for folder, slots in entries:
        for slot, artifact in slots.items():
            output = artifact if len(names[artifact]) == 1 else f"{artifact}/{slot}"
            out.setdefault(f"src/xclbins/{folder}/{slot}", set()).add(output)
    return out


def kernel_loads(catalog: dict[str, dict], assignment: dict,
                 engines: Optional[DevkitEngines] = None) -> dict[str, dict]:
    """src/xclbins/<folder>/<slot> -> {model id: family} of the catalog
    entries with a family that load it, for each slot the assignment gives a
    folder. An entry loads, from its folder (xclbin_folder: its xclbin_folder,
    else its name), the slots its own assignment entry gives that folder, or
    with no such entry (an alias: devkit_check.py catalog_aliases) every slot
    the folder's entries assign; bar, for a draft package (a base_model) with
    no entry of its own, the slots its drafter replaces (UNDRAFTED_SLOTS:
    qwen3.8-mtp's MTP head), and for any entry but a draft package those the
    engine that runs its folder loads only for a draft package
    (DRAFT_ONLY_SLOTS: verify.xclbin and the like), which the base's entry
    assigns with the rest of its folder. Both go by the families of the
    engine that runs the entry (engines, the head's engines.json:
    DevkitEngines.running_families), whatever its own family and whether
    its own entry gives its folder, and by its base's family (a draft
    package), its own (its own entry gives its folder) or those of the
    models whose entries give its folder (an alias), all there is without
    engines. The draft packages without kernels of their own are aliases:
    qwen3.5-dflash2, qwen3.8-dflash2, qwen4-dflash2, inkling-2-dflash2 and
    lfm3-dspark name their base model's folder in xclbin_folder and run its
    engine (builtin_backends.cpp) with the draft package
    (draft_model_path), so each loads its base's kernels and the
    speculative ones besides, which neither the base nor a model the engine
    runs without one loads: qwen4-lowmem:35b-a3b, an alias of its base's
    family, and ornith1.5:9b, an alias of a family of its own, which runs
    the Qwen3.5-9B engine from qwen3.5:9b's folder, as would a model of a
    family of its own with an entry of its own copied from qwen3.5:9b's. A
    draft package with an entry of its own loads what the entry assigns;
    one with no xclbin_folder loads its own name's folder
    (model_list::resolve_source), as gemma4-mtp:e4b does, which has an
    entry of its own."""
    slots: dict[str, set] = {}
    # folder -> the families of the catalog models whose own entries give
    # it, whose engine runs it: an alias's, whatever its own family, and a
    # draft package's when the catalog lacks its base.
    givers: dict[str, set] = {}
    for model, assigned in assignment.items():
        got = assigned_slots(assigned)
        if got is None:
            continue
        slots.setdefault(got[0], set()).update(got[1])
        if isinstance(catalog.get(model), dict) and family_of(catalog[model]):
            givers.setdefault(got[0], set()).add(family_of(catalog[model]))
    out: dict[str, dict] = {}
    for model, entry in catalog.items():
        family, folder = family_of(entry), xclbin_folder(entry)
        if not family or not folder:
            continue
        own = assigned_slots(assignment.get(model))
        mine = own is not None and own[0] == folder
        loaded = set(own[1] if mine else slots.get(folder, ()))
        base = entry.get("base_model")
        unit = engines.running_families(model, family) if engines is not None else set()
        if isinstance(base, str) and not mine:
            # A draft package: every slot of its folder, bar those its drafter replaces.
            base_family = family_of(catalog[base]) if isinstance(catalog.get(base), dict) else ""
            for name in unit | ({base_family} if base_family else givers.get(folder, set())):
                loaded -= UNDRAFTED_SLOTS.get(name, frozenset())
        elif not isinstance(base, str):
            for name in unit | ({family} if mine else givers.get(folder) or {family}):
                loaded -= DRAFT_ONLY_SLOTS.get(name, frozenset())
        for slot in loaded:
            out.setdefault(f"src/xclbins/{folder}/{slot}", {})[model] = family
    return out


def catalog_size(catalog: dict[str, dict], model: str) -> float:
    """A catalog entry's size in bytes; inf when it gives none."""
    value = (catalog.get(model) or {}).get("size")
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else math.inf


def download_size(catalog: dict[str, dict], model: str) -> float:
    """What testing a catalog model downloads: its size, plus its base's
    for a draft package over one (base_model), which flm pull fetches first."""
    base = (catalog.get(model) or {}).get("base_model")
    return catalog_size(catalog, model) + (catalog_size(catalog, base) if isinstance(base, str) and base else 0)


def pick_kernel_models(outputs: dict, tested: set, size: dict) -> tuple[dict, dict]:
    """(model -> the outputs it is picked for, output -> a model of tested
    that loads it), for changed kernel outputs (output -> the models a runner
    runs that load it): an output a model of tested (one the run tests
    anyway) loads gets no pick; any other, the smallest model that loads it
    (size: download_size; then model id). One no model a runner runs loads
    is in neither."""
    picks: dict = {}
    covered: dict = {}

    def key(model: str) -> tuple:
        return size.get(model, math.inf), model

    for output in sorted(outputs):
        loaders = set(outputs[output])
        if loaders & tested:
            covered[output] = min(loaders & tested, key=key)
        elif loaders:
            picks.setdefault(min(loaders, key=key), []).append(output)
    return picks, covered


def one_kernel_model_per_family(reached: dict, size: dict, prefer: Optional[dict] = None) -> list:
    """The models npu_test plan.py tested for a kernel change before kernels
    were picked output by output, and what kernel_models and devkit_stage.py
    fall back to when an output cannot be mapped: of reached (model id ->
    family), one per family, prefer's pick (PR_CHAT, which devkit_stage.py
    passes) when it is one of them, else the smallest (size: catalog size;
    then model id). changes.py passes no prefer: it cannot import PR_CHAT
    (npu_test), as the build judge runs it from main's script/ci tree alone,
    so it gives each family's smallest."""
    families: dict = {}
    for model, family in reached.items():
        families.setdefault(family, []).append(model)
    out = []
    for family, models in families.items():
        pick = (prefer or {}).get(family)
        out.append(pick if pick in models else min(models, key=lambda m: (size.get(m, math.inf), m)))
    return sorted(out)


def blob_id(data: bytes) -> str:
    """The git blob id of data (git hash-object)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def head_blobs(paths: list[str], git, root: Path) -> Optional[dict]:
    """path -> its blob id at the head, "" for one the head has no file at,
    for each of paths; None when that cannot be told: git's answer
    (Git.head_blobs; a stand-in without it cannot tell), else without git
    the checkout at root, where a missing file may be deleted or unknown."""
    if not paths:
        return {}
    if git is not None:
        return git.head_blobs(paths) if hasattr(git, "head_blobs") else None
    out = {}
    for path in paths:
        try:
            out[path] = blob_id((root / path).read_bytes())
        except OSError:
            return None
    return out


@dataclass
class KernelIndex:
    """The changed kernel files (src/xclbins/<folder>/<file>) by output, and
    the models that load them (kernel_index; add_family_hit)."""
    # xclbin_folder_models of the head catalog: the models a kernel
    # folder's change reaches (kernel_models).
    folder_models: dict = field(default_factory=dict)
    # path -> (output, {model id: family} of the models a runner runs that
    # load it). The output is the one the head's kernel_assignment.json
    # puts in the file's slot (slot_outputs: the artifact, or
    # "<artifact>/<slot>" for an artifact of several designs); for a file
    # it gives no one output, "blob <id>" (its content at the head:
    # identical files in several folders are one output) or "deleted
    # <path>". The models that load an assigned slot are kernel_loads',
    # those of any other file every model of its folder.
    outputs: dict = field(default_factory=dict)
    # path -> why it is not in outputs (add_family_hit's reason line).
    why: dict = field(default_factory=dict)
    # model id -> (download_size, catalog_size, whether a runner runs it:
    # an NPU entry for a runner's platform, split_downloads).
    sizes: dict = field(default_factory=dict)


def kernel_index(files: Iterable[str], git, head_catalog: dict[str, dict], root: Path,
                 engines: Optional[DevkitEngines] = None) -> KernelIndex:
    """The KernelIndex of the changed files (none read unless one is a
    kernel file): kernel_assignment.json and each file's content from the
    head (git), else the checkout at root; engines, the head's engines.json,
    tells the engine that runs each model (kernel_loads). When the
    assignment cannot be read, no file is mapped; when a file the
    assignment gives no one output has content that cannot be read, that
    file is not."""
    index = KernelIndex(folder_models=xclbin_folder_models(head_catalog))
    paths = sorted({f for f in files if XCLBIN_FOLDER.match(f)})
    if not paths:
        return index
    runs = set(split_downloads(head_catalog, head_catalog)[0])
    index.sizes = {m: (download_size(head_catalog, m), catalog_size(head_catalog, m), m in runs)
                   for m in head_catalog}
    text = git.show("head", KERNEL_ASSIGNMENT) if git else None
    if text is None:
        try:
            text = (root / KERNEL_ASSIGNMENT).read_text(encoding="utf-8")
        except OSError:
            text = None
    assignment = load_assignment(text)
    if assignment is None:
        index.why = {path: f"{KERNEL_ASSIGNMENT} cannot be read at the head" for path in paths}
        return index
    loads, assigned = kernel_loads(head_catalog, assignment, engines), slot_outputs(assignment)
    blobs = head_blobs([p for p in paths if len(assigned.get(p, ())) != 1], git, root)
    for path in paths:
        if len(assigned.get(path, ())) == 1:
            output = next(iter(assigned[path]))
        elif blobs is None:
            index.why[path] = (f"{KERNEL_ASSIGNMENT} gives its slot no one artifact, and its content at the head "
                               "cannot be read")
            continue
        else:
            output = f"blob {blobs[path]}" if blobs.get(path) else f"deleted {path}"
        loaders = loads.get(path, {}) if path in assigned else index.folder_models.get(
            XCLBIN_FOLDER.match(path).group(1), {})
        index.outputs[path] = (output, {m: family for m, family in loaders.items() if m in runs})
    return index


# A new model's wiring (model_wiring). Beside its own files (catalog entries,
# frontend, engine headers and library, kernels), a pull request that adds or
# changes a model edits three shared ones:
#   src/common/AutoModel/builtin_frontends.cpp  #include "AutoModel/modeling_<name>.hpp"
#                                               Register<Class>(registry, "family");
#   src/common/AutoModel/builtin_backends.cpp   #include "models/<name>/flm/aie2p/<engine>.hpp"
#                                               RegisterFlm<engine>(registry, "family");
#   src/CMakeLists.txt                          its engine library, in set(FLM_ENGINE_LINK_LIBS ...)
#                                               or a list(APPEND FLM_ENGINE_LINK_LIBS ...)
# The model pull requests in src/CMakeLists.txt's history add to that list
# and nothing else; only speech models also edit the lists of the audio
# engines a text-only build leaves out, and those fail closed. As files the
# three are code no family owns (every suite and the server panel), on the
# oga-hipep path (HIPEP_SHARED), and src/CMakeLists.txt is SOURCE_BUILD, so
# every model pull request ran the whole tier. On a pull request, when both
# sides can be read and nothing else in the file changed (comments and
# whitespace aside), the change reaches only the families whose lines it
# adds, removes or edits: a registration's own family, an #include's or a
# library's through engine_families and SUBSYSTEMS (engines.json, the
# frontend registry, as for the files themselves), each as its engine (a
# backend registration, an engine header, a library: code_families) or its
# frontend (a frontend registration or header: frontend_families) would:
# one model of each (one_model_families; a draft family of two kinds of
# drafter every model). A family served by speech code (ASR_ONLY: the
# qwen3_asr and whisper engines, the qwen3_asr frontend; speech_families)
# also gets what that code's own files get: the whole ASR set and the server
# panel, which unconfine the change. Test Windows HIPEP runs for a family
# with an oga-hipep entry only, as for its frontend (gpu_path_families);
# src/CMakeLists.txt stays a build and .deb input (DEB_INPUTS), and reaches
# the models-from-source jobs only when a library they build (add_library in
# SOURCE_BUILD_CMAKE: the gemma4e engine), or one that compiles its code or
# whose code it compiles (engines.json "uses": the other gemma4e engines,
# which those packages link against the library they build), is one that
# changed. It fails closed, to the file's rules on any other event, when a
# side cannot be read (no git base: --files without --base), a line that
# registers or links does not parse (registry_items, link_list_items: a
# registry call inside a registration's arguments, a line ending in a
# backslash and then spaces, which compilers read apart, a NUL byte), a name
# or #include maps to no family, the change reaches no family the head
# catalog lists (comments or whitespace alone, an unlisted family's line),
# the same lines come in another order (which registration or library wins
# can depend on it; within a run, or the lines alone moved across runs), or
# anything else changed. Beside a family speech code serves that the pull
# request touches, such an edit may be that family's wiring, so it is speech
# code too, as the wiring read would be (add_unread_wiring): failing closed
# never tests less than reading. The pull request's merge queue entry reads
# it the same way (Decision.pr_selection); every other event keeps the
# file's rules, and the nightly's full tier is the net for whatever a
# registration or a link does beyond its families (Decision.families_only).
BUILTIN_BACKENDS = "src/common/AutoModel/builtin_backends.cpp"
PRODUCT_CMAKE = "src/CMakeLists.txt"
WIRING_FILES = (BUILTIN_FRONTENDS, BUILTIN_BACKENDS, PRODUCT_CMAKE)
# The registries' function that registers every family, and the name of its
# registry parameter.
REGISTRY_FUNCTION = re.compile(r"\bvoid\s+register_builtin_(?:frontends|backends)\s*\(\s*[\w:]+\s*&\s*(\w+)\s*\)\s*\{")
# The registrations in its body: Register<Class>(registry, "family"); and
# RegisterFlm<engine>(registry, "family"); whole, string literals after the
# family too (the aie4 dev kit's RegisterFlm<engine>(registry, "family",
# "library")), and registry.register_*("family", ...); and
# registry.replace_*("family", ...); (the embedding frontends, the core and
# oga-hipep backends, the test builds' fake engine) up to the family, with
# the registry parameter's name for {} (group 1: the "(" closing() matches).
# Any other Register* name or use of the registry in the body, in a
# registration's arguments too, does not parse.
TEMPLATE_REGISTRATION = re.compile(r'\bRegister\w*\s*<\s*[\w:]+\s*>\s*\(\s*(\w+)\s*,\s*"([^"\\\n]+)"'
                                   r'(?:\s*,\s*"[^"\\\n]*")*\s*\)\s*;')
# A backslash, then spaces or tabs, at the end of a line: GCC, Clang and
# C++23 join the next line to it (a // comment that ends so takes that line
# in), an older MSVC need not, and cpp_code does not. A registry with one
# means two things, so registry_items fails closed on it.
SPACED_SPLICE = re.compile(r"\\[ \t\f\v]+\r?\n")
METHOD_REGISTRATION = r'\b{}\s*\.\s*(?:register|replace)_\w+\s*(\()\s*"([^"\\\n]+)"\s*,'
INCLUDE_LINE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*("[^"\n]*"|<[^>\n]*>)[ \t]*$', re.MULTILINE)
CPP_LITERAL = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')
# CMake: comments (a line's #..., a #[[...]] bracket comment), and what no
# comment starts in: an escape (\" and \# in an unquoted argument), a quoted
# and a bracket argument (cmake_code; CMAKE_LITERAL, the latter three).
CMAKE_SKIP = re.compile(r'\\.|"(?:\\.|[^"\\])*"|\[(=*)\[.*?\]\1\]|#\[(=*)\[.*?\]\2\]|#[^\n]*', re.DOTALL)
CMAKE_LITERAL = re.compile(r'\\.|"(?:\\.|[^"\\])*"|\[(=*)\[.*?\]\1\]', re.DOTALL)
# set(FLM_ENGINE_LINK_LIBS and list(APPEND FLM_ENGINE_LINK_LIBS, up to the
# names; list's other subcommands (REMOVE_ITEM), the foreach and the link are
# the file's other lines.
ENGINE_LINK_LIST = re.compile(r"(?<![\w$.{}-])((?i:set|list))\s*\(\s*(APPEND\s+)?FLM_ENGINE_LINK_LIBS(?![\w.-])")
CMAKE_NAME = re.compile(r"[A-Za-z_]\w*")
ADD_LIBRARY = re.compile(r"(?<![\w$.{}-])(?i:add_library)\s*\(\s*([A-Za-z_][\w.+-]*)")


@dataclass(frozen=True)
class Wiring:
    """A pull request's change to one of WIRING_FILES that is only a model's
    wiring (model_wiring): what changed (why, for the reasons), the families
    it reaches, whether they count as their frontend's (frontend_families)
    or their engine's (code_families; one model of each either way,
    add_family_hit), whether it still reaches the models-from-source jobs
    (SOURCE_BUILD), and those of its families speech code serves
    (speech_families; or an ASR_ONLY header or library whose line
    changed), which get what that code's files get (add_wiring)."""
    why: str
    families: tuple
    frontend: bool
    source: bool
    speech: tuple = ()


def family_hit(path: str, xclbin_families: dict[str, set], tables: FamilyTables) -> Optional[tuple]:
    """(why, families) for a file: engine_families', else its SUBSYSTEMS
    row's; None for neither (_decide's lookup, which model_wiring maps an
    #include by)."""
    hit = engine_families(path, xclbin_families, tables)
    if hit is None:
        hit = next(((why, fams) for why, pattern, fams in SUBSYSTEMS if re.match(pattern, path)), None)
    return hit


def cmake_code(text: str) -> str:
    """CMake source with its comments blanked (a bracket comment keeps its
    newlines), quoted and bracket arguments kept: a statement in a comment is
    none."""
    return CMAKE_SKIP.sub(lambda m: "\n" * m.group(0).count("\n") if m.group(0)[0] == "#" else m.group(0), text)


def squeeze(text: str, literal: re.Pattern, lines: bool = True) -> str:
    """text with each run of whitespace outside literal's matches made one
    newline when it holds one (and lines), else one space, and the literals
    kept as they are: the same code however it is indented or spaced, its
    lines kept for the preprocessor and CMake, whose statements end there."""
    def ws(part: str) -> str:
        return re.sub(r"\s+", lambda w: "\n" if lines and "\n" in w.group(0) else " ", part)

    out, at = [], 0
    for m in literal.finditer(text):
        out += [ws(text[at:m.start()]), m.group(0)]
        at = m.end()
    out.append(ws(text[at:]))
    return "".join(out).strip()


def closing(code: str, at: int) -> Optional[int]:
    """The index past the bracket that closes code[at] (a "(" or "{"), C++
    string and character literals skipped; None when it does not close."""
    close = {"(": ")", "{": "}"}.get(code[at])
    if close is None:
        return None
    depth, i = 0, at
    while i < len(code):
        if code[i] in "\"'":
            m = CPP_LITERAL.match(code, i)
            if m is None:
                return None
            i = m.end()
            continue
        depth += (code[i] == code[at]) - (code[i] == close)
        if depth == 0:
            return i + 1
        i += 1
    return None


def in_literal(literals: list, at: int) -> bool:
    """Whether position at falls inside one of literals (spans)."""
    return any(start < at < end for start, end in literals)


def skeleton_runs(code: str, spans: list, literal: re.Pattern) -> tuple[list, list]:
    """(skeleton, runs): code's lines (squeeze) with each span (start, end,
    kind, item), in order, made one line of its kind, and the lines of one
    kind that follow each other (with nothing but whitespace between) made
    one: the run of their items, in order. Two sides whose skeletons are
    equal differ only in their runs' items."""
    parts, at = [], 0
    for i, (start, end, _, _) in enumerate(spans):
        parts += [code[at:start], f"\n\0{i}\n"]
        at = end
    parts.append(code[at:])
    skeleton, runs = [], []
    for line in squeeze("".join(parts), literal).split("\n"):
        if not line.startswith("\0"):
            skeleton.append(line)
            continue
        _, _, kind, item = spans[int(line[1:])]
        if skeleton and skeleton[-1] == f"\0{kind}":
            runs[-1].append(item)
        else:
            skeleton.append(f"\0{kind}")
            runs.append([item])
    return skeleton, runs


def runs_diff(base_runs: list, head_runs: list) -> tuple[Optional[tuple], str]:
    """((removed, added), "") between two sides' runs (skeleton_runs; equal
    skeletons, so as many runs), the items each run lost and gained, in
    order; (None, why) when a run holds an item twice, the items it keeps
    come in another order, or the two sides hold the same items in another
    order (one moved into another run, an #if block's say). A move beside
    other changes reads as its item removed and added: its family counts."""
    b_all, h_all = [x for run in base_runs for x in run], [x for run in head_runs for x in run]
    if b_all != h_all and sorted(b_all) == sorted(h_all):
        return None, "the same lines in another order"
    removed, added = [], []
    for b, h in zip(base_runs, head_runs):
        if b == h:
            continue
        if len(set(b)) < len(b) or len(set(h)) < len(h):
            return None, "a line is there twice"
        gone, new = [x for x in b if x not in h], [x for x in h if x not in b]
        if [x for x in b if x not in gone] != [x for x in h if x not in new]:
            return None, "lines that stay come in another order"
        removed += gone
        added += new
    return (removed, added), ""


def starts_statement(code: str, start: int, floor: int) -> bool:
    """Whether the C++ statement at code[start] stands on its own: what is
    before it (from floor), preprocessor lines aside, ends a statement or
    opens or closes a block; not the body of an if, else or loop without
    braces, which a line added beside it would leave or join."""
    before = code[floor:start]
    while True:
        before = before.rstrip()
        last = before.rsplit("\n", 1)[-1]
        if not last.lstrip().startswith("#"):
            return not before or before[-1] in ";{}"
        before = before[:len(before) - len(last)]


def registry_items(text: str) -> tuple[Optional[tuple], str]:
    """builtin_frontends.cpp or builtin_backends.cpp as model_wiring reads
    them: ((skeleton, runs), "") (skeleton_runs), whose items are (kind, key,
    text) for each #include ("include", its target) and each registration
    in REGISTRY_FUNCTION's body ("register", its family; text: the whole
    statement, squeezed). (None, why) when the body is not there once, or a
    registration does not parse: another Register* or use of the registry
    (in a registration's own arguments too), a family that is no string, a
    statement on a preprocessor line or the body of a brace-less if, else or
    loop; and for a text with a NUL byte or a line that ends in a backslash
    and then spaces (SPACED_SPLICE)."""
    if "\0" in text:
        return None, "a NUL byte"
    if SPACED_SPLICE.search(text):
        return None, "a line ends in a backslash and then spaces, which compilers read apart"
    code = cpp_code(text)
    literals = [m.span() for m in CPP_LITERAL.finditer(code)]
    funcs = [m for m in REGISTRY_FUNCTION.finditer(code) if not in_literal(literals, m.start())]
    if len(funcs) != 1:
        return None, "no one register_builtin_* function"
    registry, opened = funcs[0].group(1), funcs[0].end() - 1
    closed = closing(code, opened)
    if closed is None:
        return None, "the register_builtin_* function does not close"
    spans = [(m.start(), m.end(), "include", ("include", m.group(1), m.group(1)))
             for m in INCLUDE_LINE.finditer(code)]
    method = re.compile(METHOD_REGISTRATION.format(re.escape(registry)))
    at, leftover = opened + 1, []
    while True:
        found = [m for m in (TEMPLATE_REGISTRATION.search(code, at, closed), method.search(code, at, closed)) if m]
        if not found:
            break
        m = min(found, key=lambda x: x.start())
        if in_literal(literals, m.start()):
            return None, "a string holds a registration"
        if m.re is TEMPLATE_REGISTRATION:
            if m.group(1) != registry:
                return None, f"{m.group(0)!r} registers into something else than {registry}"
            end, family = m.end(), m.group(2)
        else:
            shut = closing(code, m.start(1))
            tail = re.match(r"\s*;", code[shut:closed]) if shut is not None else None
            if tail is None:
                return None, f"{squeeze(m.group(0), CPP_LITERAL, False)!r}... does not end with );"
            # Its arguments are its family's item: a registration or registry
            # call among them would register another family unseen.
            inner = re.search(rf"\bRegister\w*|\b{re.escape(registry)}\b", code[m.end():shut])
            if inner:
                return None, (f"{squeeze(m.group(0), CPP_LITERAL, False)!r}... registers more than its family "
                              f"({inner.group(0)} in its arguments)")
            end, family = shut + tail.end(), m.group(2)
        statement = code[m.start():end]
        if re.search(r"\n[ \t]*#", statement) or not starts_statement(code, m.start(), opened + 1):
            return None, f"{squeeze(statement, CPP_LITERAL, False)[:60]!r} is not a statement of its own"
        spans.append((m.start(), end, "register", ("register", family, squeeze(statement, CPP_LITERAL, False))))
        leftover.append(code[at:m.start()])
        at = end
    leftover.append(code[at:closed])
    stray = re.search(rf"\bRegister\w*|\b{re.escape(registry)}\b", "".join(leftover))
    if stray:
        return None, f"{stray.group(0)} is used in a way this does not read"
    return skeleton_runs(code, sorted(spans), CPP_LITERAL), ""


def registry_change(path: str, base_text: str, head_text: str, xclbin_families: dict[str, set],
                    tables: FamilyTables) -> tuple[Optional[Wiring], str]:
    """(Wiring, what changed) when the change to a registry (path:
    builtin_frontends.cpp or builtin_backends.cpp) is only its registrations
    and #includes (registry_items: the rest the same, comments and
    whitespace aside); (None, why) otherwise. The families: those of the
    registrations added, removed or edited, and of the #includes added or
    removed (the file "src/include/<target>" names: family_hit); a frontend
    registry's count as their frontend's, a backend registry's as their
    engine's, and an ASR_ONLY header's as speech code's (Wiring.speech)."""
    sides = [registry_items(text) for text in (base_text, head_text)]
    for side, (parsed, why) in zip(("base", "head"), sides):
        if parsed is None:
            return None, f"at {side}, {why}"
    (b_skeleton, b_runs), (h_skeleton, h_runs) = sides[0][0], sides[1][0]
    if b_skeleton != h_skeleton:
        return None, "a line besides its registrations and #includes changed"
    diff, why = runs_diff(b_runs, h_runs)
    if diff is None:
        return None, why
    fams, changed, speech = set(), [], set()
    for sign, items in (("-", diff[0]), ("+", diff[1])):
        for kind, key, _ in items:
            if kind == "register":
                fams.add(key)
                changed.append(f"{sign}{key}")
                continue
            target = posixpath.normpath(f"src/include/{key[1:-1]}") if key.startswith('"') else ""
            hit = family_hit(target, xclbin_families, tables) if target.startswith("src/include/") else None
            if not (hit and hit[1]):
                return None, f"#include {key} maps to no family"
            fams |= set(hit[1])
            speech |= set(hit[1]) if ASR_ONLY.match(target) else set()
            changed.append(f"{sign}#include {key}")
    what = ", ".join(dict.fromkeys(changed)) or "comments or whitespace"
    return Wiring(f"registrations and #includes: {what}", tuple(sorted(fams)), path == BUILTIN_FRONTENDS,
                  True, tuple(sorted(speech))), what


def link_list_items(text: str) -> tuple[Optional[tuple], str]:
    """src/CMakeLists.txt as model_wiring reads it: ((skeleton, runs), "")
    (skeleton_runs), whose items are its set(FLM_ENGINE_LINK_LIBS ...) and
    list(APPEND FLM_ENGINE_LINK_LIBS ...) statements, (kind, names): "set"
    or "append", and the libraries. (None, why) when one holds anything but
    plain names (a variable, a generator expression, a quoted argument), a
    run sets the list after another statement of it, or the text holds a NUL
    byte."""
    if "\0" in text:
        return None, "a NUL byte"
    code = cmake_code(text)
    literals = [m.span() for m in CMAKE_LITERAL.finditer(code)]
    spans = []
    for m in ENGINE_LINK_LIST.finditer(code):
        if in_literal(literals, m.start()):
            continue
        kind = m.group(1).lower()
        if (kind == "set") == bool(m.group(2)):
            return None, f"{m.group(0)!r} is no set( or list(APPEND of the engine list"
        end = code.find(")", m.end())
        names = code[m.end():end].split() if end >= 0 else ["("]
        if not all(CMAKE_NAME.fullmatch(n) for n in names):
            return None, f"{m.group(0)} ...) holds more than plain names"
        spans.append((m.start(), end + 1, "link", ("set" if kind == "set" else "append", tuple(names))))
    skeleton, runs = skeleton_runs(code, spans, CMAKE_LITERAL)
    if any(kind != "append" for run in runs for kind, _ in run[1:]):
        return None, "set(FLM_ENGINE_LINK_LIBS ...) follows another statement of the list"
    return (skeleton, runs), ""


def source_build_libraries(repo: Path) -> Optional[frozenset]:
    """The libraries the models-from-source build defines (add_library in
    the SOURCE_BUILD_CMAKE files of repo's checkout: the gemma4e engine's);
    None when none of those files can be read."""
    texts = [read_file(repo, rel) for rel in SOURCE_BUILD_CMAKE]
    if all(text is None for text in texts):
        return None
    return frozenset(m.group(1) for text in texts if text for m in ADD_LIBRARY.finditer(cmake_code(text)))


def source_build_reach(engines: Optional[DevkitEngines], built: frozenset) -> Optional[frozenset]:
    """The engine libraries a change of which in the link list reaches the
    models-from-source packages: those they build (built:
    source_build_libraries), the engines whose code those compile
    (engines.json "uses", transitively), and every engine that compiles the
    code of one of them (DevkitEngines.with_users: gemma4e_flash, _dflash
    and _dflash_flash, which those packages link against the gemma4e_npu
    they build). None without engines.json."""
    if engines is None:
        return None
    used, todo = set(built), list(built)
    while todo:
        for name in engines.engines.get(todo.pop(), {}).get("uses") or []:
            if name not in used:
                used.add(name)
                todo.append(name)
    return frozenset(engines.with_users(used))


def link_list_change(base_text: str, head_text: str, tables: FamilyTables, repo: Path,
                     engines: Optional[DevkitEngines] = None) -> tuple[Optional[Wiring], str]:
    """(Wiring, what changed) when the change to src/CMakeLists.txt is only
    engine libraries added to or removed from its link list
    (link_list_items: the rest the same, comments and whitespace aside, and
    each run still set or appended to as before); (None, why) otherwise, as
    for a library that is no catalog family's engine (tables.engine, as
    engine_families reads src/lib: q4_npu_eXpress, which every engine uses,
    and an engine registered for no family fail closed). Their families
    count as their engine's; the models-from-source jobs still run when one
    is a library they build or link against it (source_build_reach, from
    source_build_libraries and engines, the head engines.json; either
    unreadable: they run)."""
    sides = [link_list_items(text) for text in (base_text, head_text)]
    for side, (parsed, why) in zip(("base", "head"), sides):
        if parsed is None:
            return None, f"at {side}, {why}"
    (b_skeleton, b_runs), (h_skeleton, h_runs) = sides[0][0], sides[1][0]
    if b_skeleton != h_skeleton:
        return None, "a line besides the engine libraries of FLM_ENGINE_LINK_LIBS changed"
    if [run[0][0] for run in b_runs] != [run[0][0] for run in h_runs]:
        return None, "a set(FLM_ENGINE_LINK_LIBS ...) became a list(APPEND ...), or the other way"
    diff, why = runs_diff([[n for _, names in run for n in names] for run in b_runs],
                          [[n for _, names in run for n in names] for run in h_runs])
    if diff is None:
        return None, why
    fams, changed, speech = set(), [], set()
    for sign, names in (("-", diff[0]), ("+", diff[1])):
        for name in names:
            served = tables.engine(name[:-4] if name.endswith("_npu") else name)
            if not served:
                return None, f"{name} is no engine library of a catalog family"
            fams |= set(served)
            speech |= set(served) if ASR_ONLY.match(f"src/lib/xrt/lib{name}.so") else set()
            changed.append(f"{sign}{name}")
    built = source_build_libraries(repo)
    reach = source_build_reach(engines, built) if built is not None else None
    source = reach is None or bool(set(diff[0] + diff[1]) & reach)
    what = ", ".join(dict.fromkeys(changed)) or "comments or whitespace"
    return Wiring(f"engine link list: {what}", tuple(sorted(fams)), False, source, tuple(sorted(speech))), what


def speech_families(tables: FamilyTables) -> set:
    """The families speech code serves (tables: family_tables'): those of an
    engine whose library or headers are ASR_ONLY (qwen3_asr, whisper) and of
    a frontend whose header is (qwen3_asr): a change to that code runs the
    whole ASR set and the server panel, so a model's wiring of theirs does
    too (add_wiring)."""
    out: set = set()
    for name, fams in tables.engines.items():
        if any(ASR_ONLY.match(p) for p in (f"src/lib/xrt/lib{name}_npu.so", f"src/lib/xrt/lib{name}.so",
                                           f"src/include/models/{name}/")):
            out |= set(fams or ())
    for name, fams in (tables.frontends or {}).items():
        if ASR_ONLY.match(f"src/include/AutoModel/modeling_{name}.hpp"):
            out |= set(fams or ())
    return out


def model_wiring(d: Decision, code: list[str], git, head_catalog: dict[str, dict],
                 engines: Optional[DevkitEngines], xclbin_families: dict[str, set], tables: FamilyTables,
                 repo: Path) -> dict:
    """The WIRING_FILES among code whose change, on a pull request, is only
    a model's wiring (see BUILTIN_BACKENDS) that reaches a family the head
    catalog lists (head_catalog; engines: the head engines.json): path ->
    Wiring, each with its reason in d; for the others, why they keep their
    rules. _decide calls it for a pull request only."""
    out = {}
    listed = {family_of(e) for e in (head_catalog or {}).values()} - {""}
    speech = speech_families(tables)
    if hasattr(git, "prefetch"):
        git.prefetch([f for f in code if f in WIRING_FILES])
    for path in code:
        if path not in WIRING_FILES:
            continue
        base = git.show("base", path) if git is not None else None
        head = git.show("head", path) if git is not None else None
        if base is None or head is None:
            wiring, what = None, "a side cannot be read"
        elif path == PRODUCT_CMAKE:
            wiring, what = link_list_change(base, head, tables, repo, engines)
        else:
            wiring, what = registry_change(path, base, head, xclbin_families, tables)
        # Comments alone, or an unlisted family's line, reach nothing a run
        # could test: the path decides, as before (not every suite with no
        # panel, which a wiring that names no family would select).
        if wiring is not None and not set(wiring.families) & listed:
            wiring, what = None, (f"{what}, which reaches no family the head catalog lists" if listed
                                  else "the head catalog cannot be read")
        if wiring is None:
            d.reasons.append(f"{path}: not only a model's wiring ({what}): decided by its path")
            continue
        wiring = Wiring(wiring.why, wiring.families, wiring.frontend, wiring.source,
                        tuple(sorted((set(wiring.families) & speech) | set(wiring.speech))))
        out[path] = wiring
        kind = "a frontend" if wiring.frontend else "an engine"
        extra = "" if path != PRODUCT_CMAKE else "; still a build and .deb input" + (
            "" if wiring.source else ", and no input of the models-from-source jobs (no library they build or "
                                     "link against it changed)")
        if wiring.speech:
            d.reasons.append(f"{path}: only a model's wiring changed ({wiring.why}): on a pull request it reaches "
                             f"{', '.join(wiring.families)}, as {kind} of theirs would, and as speech code "
                             f"({', '.join(wiring.speech)}: ASR_ONLY) the whole ASR set and the server panel; not "
                             f"every suite or Test Windows HIPEP as code no family owns{extra}")
            continue
        d.reasons.append(f"{path}: only a model's wiring changed ({wiring.why}): on a pull request it reaches "
                         f"{', '.join(wiring.families)} alone, as {kind} of theirs would, not every suite, the "
                         f"server panel and Test Windows HIPEP as code no family owns{extra}")
    return out


def add_wiring(d: Decision, path: str, wiring: Wiring, head_catalog: dict[str, dict],
               gpu_fams: Optional[set]) -> None:
    """What a model's wiring (model_wiring) selects on a pull request: its
    families, as their frontend's or engine's (add_family_hit), the suites
    that test them, and Test Windows HIPEP for those with an oga-hipep entry
    (gpu_path_families), as a frontend of theirs would. It unconfines
    nothing: its families are the touched ones, beside which code no family
    owns runs the stand-in panel (Decision.model_panel). A family speech
    code serves (Wiring.speech) also gets what an ASR_ONLY file does: the
    whole ASR set (asr_full) and the server panel, which unconfines the
    change as speech code (UNCONFINE_KINDS "speech"), so the stand-in panel
    never runs for it; so does a registry or link-list edit model_wiring
    does not read, beside such a family the change touches
    (add_unread_wiring)."""
    if not wiring.families:
        return
    add_family_hit(d, path, (wiring.why, wiring.families), wiring.frontend)
    d.add_suites(family_suites(wiring.families, head_catalog))
    if wiring.speech:
        d.unconfine(f"{path} wires the speech code of {', '.join(wiring.speech)}, which the whole ASR set tests",
                    "speech")
        add_panel(d, path)
        d.asr_full = True
        d.add_suites({"asr"})
    gpu = set(wiring.families) if gpu_fams is None else set(wiring.families) & gpu_fams
    if gpu:
        d.gpu_path_families |= gpu
        d.reach_hipep(f"{path}: {', '.join(sorted(gpu))} also run oga-hipep models, which Test Windows HIPEP tests")


def add_unread_wiring(d: Decision, code: list[str], wired: dict, tables: FamilyTables,
                      head_catalog: dict[str, dict]) -> None:
    """A pull request's registry or link-list edit that model_wiring did
    not read as a model's wiring (WIRING_FILES among code, not in wired: it
    fails closed, and its path decides it, as code no family owns, "shared")
    beside a family speech code serves (speech_families) that the change
    touches: its families, those code reaches (frontend_families,
    code_families) and those of the models whose kernels it changes
    (kernel_models), its new models' families, and the families of the
    dev-kit engines it stages (devkit_families; not every engine's,
    devkit_everything). The edit may be that family's
    wiring, a speech model's registrations in an #ifndef FLM_NO_AUDIO block
    of their own, say, which read would run the whole ASR set and the server
    panel (add_wiring). Decided by its path alone, beside the touched
    families it would run the stand-in panel (Decision.model_panel), whose
    asr suites run no fixed model: the speech the pull request is about
    would be tested less than its wiring read is, and less than the server
    panel, which ran before the stand-in, tests it. So it also gets what a
    speech family's wiring gets: it unconfines the change as speech code
    (UNCONFINE_KINDS "speech": the server panel) and runs the whole ASR set
    (asr_full). Failing closed then never tests less than reading the
    wiring would. Beside families no speech code serves, the path's rules
    alone decide it (beside the touched families, the stand-in). Called
    after the catalog files (add_catalog_files), which add a new model's
    family; ci_select.py calls it too."""
    if not d.pr_selection():
        return
    unread = [f for f in code if f in WIRING_FILES and f not in wired]
    if not unread:
        return
    touched = d.families | d.frontend_families | d.code_families | d.kernel_families() | {
        family_of(head_catalog[m]) for m in d.new_models if m in (head_catalog or {})}
    if not d.devkit_everything:
        touched |= d.devkit_families
    speech = sorted(speech_families(tables) & touched)
    if not speech:
        return
    for path in unread:
        d.unconfine(f"{path} is not read as a model's wiring, beside {', '.join(speech)}, which speech code serves",
                    "speech")
        add_panel(d, path)
    d.asr_full = True
    d.add_suites({"asr"})
    more = f" and {len(unread) - 1} more" if len(unread) > 1 else ""
    d.reasons.append(f"{unread[0]}{more}: not read as a model's wiring, beside {', '.join(speech)}, which speech code "
                     "serves (speech_families) and the change touches: it may be their wiring, so it gets what "
                     "theirs read does, the whole ASR set and the server panel (as speech code), not the stand-in")


def load_devkit_engines(text: Optional[str] = None) -> Optional[DevkitEngines]:
    """engines.json from text, else from the checkout; None if unreadable."""
    if text is None:
        try:
            text = (REPO_ROOT / DEVKIT_ENGINES).read_text(encoding="utf-8")
        except OSError:
            return None
    return DevkitEngines.parse(text)


def every_engine_family(engines: Optional[DevkitEngines], catalog_text: Optional[str] = None) -> set:
    """Every dev-kit engine's families. When engines.json is unreadable, the
    family of every NPU entry of the catalog (catalog_text, the head's;
    None: the checkout's), each of which some engine serves."""
    if engines is not None:
        return engines.all_families()
    catalog = load_catalog(catalog_text) or load_catalog(read_file(REPO_ROOT, MODEL_LIST))
    return {family_of(e) for mid, e in catalog.items() if not runs_on_gpu(mid, e)} - {""}


def engine_library_files(engines: Optional[DevkitEngines], repo: Path = REPO_ROOT) -> frozenset:
    """The file names every runtime directory ships for the libraries the
    engines.json units (shared and engines) build: lib<name>.so, <name>.dll
    and <name>.lib, the names devkit_check.py's rule 7 requires. Empty when
    engines.json is unreadable, so every src/lib/xrt file stays a link input."""
    if engines is None:
        return frozenset()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import devkit_check  # noqa: E402  (reads the units' Makefile and CMakeLists.txt)
    out: set = set()
    for unit in sorted(engines.shared | set(engines.engines)):
        lib = devkit_check.unit_library(repo / devkit_check.DLL, unit, [])
        if lib:
            out |= set(devkit_check.shipped_names(lib))
    return frozenset(out)


def devkit_from_product(path: str, engine_libs: frozenset) -> Optional[set]:
    """The dev-kit areas product file path selects (DEVKIT_FROM_PRODUCT), or
    None. A dev-kit engine library in src/lib/xrt selects none: it is what a
    swap commits, not something the engines build from."""
    if path.startswith("src/lib/xrt/") and path[len("src/lib/xrt/"):] in engine_libs:
        return None
    return next((areas for rx, areas in DEVKIT_FROM_PRODUCT if rx.match(path)), None)


def devkit_wide(files: list[str], engines: Optional[DevkitEngines], git: Optional[Git]) -> tuple:
    """The engines the changed dev-kit files touch: (the first file that
    needs every engine's families, or None; the first of those whose reach
    is not known, or None: engines.json unreadable or not comparable with
    the base, a file in no dev-kit area, rather than shared code every
    engine builds; the engines the others touch). ci_select.py calls it too."""
    everything = unknown = None
    hit: set = set()
    for path in files:
        if not path.startswith(DEVKIT_DLL) or is_non_code(path) or DEVKIT_DLL_NO_BUILD.match(path):
            continue
        if path == DEVKIT_ENGINES:
            changed = devkit_engines_diff(git, engines)
            if changed is None:
                unknown = unknown or f"{path} (cannot compare it with the base)"
                everything = everything or unknown
            else:
                hit |= changed
            continue
        if engines is None:
            unknown = unknown or f"{path} ({DEVKIT_ENGINES} unreadable)"
            everything = everything or unknown
            continue
        owners = engines.engines_of(path)
        if owners is None:
            everything = everything or f"{path} (builds into every engine)"
        else:
            hit |= owners
    for path in files:
        if path.startswith(DEVKIT_ROOT) and not is_non_code(path) and devkit_area(path) is None:
            unknown = unknown or f"{path} (in no dev-kit area)"
            everything = everything or unknown
    return everything, unknown, hit


def add_devkit_families(d: Decision, files: list[str], code: list[str],
                        engines: Optional[DevkitEngines], git: Optional[Git],
                        engine_libs: frozenset = frozenset(), catalog_text: Optional[str] = None) -> None:
    """d.devkit_families for the changed dev-kit files and the product files
    that select the dll area (see devkit_families in the docstring);
    catalog_text is the head catalog's (every_engine_family)."""
    # The first path that needs every engine's families; one whose reach is
    # not known keeps the whole tier (tier_block).
    everything, unknown, hit = devkit_wide(files, engines, git)
    d.tier_block = d.tier_block or unknown
    for path in code:
        # The dev-kit CI rebuilds the engines (every area) but stages none.
        if not DEVKIT_CI.match(path) and "dll" in (devkit_from_product(path, engine_libs) or ()):
            everything = everything or f"{path} (linked by the dev-kit engines)"
    if everything:
        d.devkit_families = every_engine_family(engines, catalog_text)
        d.devkit_everything = True
        d.reasons.append(f"{everything}: every dev-kit engine's families")
        return
    if hit and engines is not None:
        users = engines.with_users(hit)
        d.devkit_families = {f for e in users for f in engines.families(e)}
        # What devkit-stage will stage, and the changed engines and their
        # users (an engine of no family is built, not staged); an engine
        # engines.json dropped has no directory left to build. A change to
        # how the engines are built (ENGINE_BUILD_CI) beside them builds
        # every engine, as the dev-kit CI does alone.
        build = (users | engines.serving(d.devkit_families)) & set(engines.engines)
        ci = any(ENGINE_BUILD_CI.match(p) for p in code)
        if d.devkit_families < every_engine_family(engines) and build < set(engines.engines) and not ci:
            d.devkit_build = build
        more = sorted(users - hit)
        d.reasons.append(f"dev-kit engine(s) {', '.join(sorted(hit))}"
                         + (f", used by {', '.join(more)}" if more else "")
                         + f" -> families {', '.join(sorted(d.devkit_families)) or 'none'}")


def devkit_engines_diff(git: Optional[Git], head: Optional[DevkitEngines]) -> Optional[set]:
    """Engines whose engines.json entry differs between base and head (an
    engine on one side only included); None when the two cannot be read."""
    if git is None or head is None:
        return None
    base = DevkitEngines.parse(git.show("base", DEVKIT_ENGINES))
    if base is None:
        return None
    if base.shared != head.shared:
        return None
    return {e for e in set(base.engines) | set(head.engines)
            if base.engines.get(e) != head.engines.get(e)}


def bench_select():
    """devkit_bench_select.py, which imports this module."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import devkit_bench_select  # noqa: E402
    return devkit_bench_select


def add_bench_selection(d: Decision, files: list[str], git: Optional[Git],
                        engines: Optional[DevkitEngines], repo: Path) -> None:
    """d.bench_selection: the models the dev-kit benches bench
    (devkit_bench_select.py), its reasons added to d.reasons. Raises
    ConfigError for an include/models directory no engine owns."""
    select = bench_select()
    sel = select.select(files, select.Sources(git, repo), engines)
    d.bench_selection = sel
    d.reasons += sel.reasons


def decide(files: Optional[list[str]], git: Optional[Git] = None,
           head_catalog_text: Optional[str] = None,
           devkit_engines: Optional[DevkitEngines] = None,
           engine_libs: Optional[frozenset] = None,
           repo: Optional[Path] = None, pull_request: bool = False, judged: bool = False) -> Decision:
    """The decision for a list of changed files (None: git could not tell);
    see _decide. judged: this copy is main's, judging a pull request's
    build (--build-judge, add_binary). devkit_runtimes is "hrx" alone when
    the HRX pin (HRX_PIN) changed and the rest, decided on its own, would
    build no XRT engine: it stages none (no engine family) and holds neither
    dev-kit CI (which builds every area to exercise it) nor a src/lib/xrt
    file (a library an earlier swap brought in: the XRT engines are rebuilt
    from the current source, so a stale one asks for a swap again).
    pull_request: the change is a pull request's or its merge queue entry's
    (--event pull_request or merge_group: Decision.pr_selection), which
    reads a model's wiring and the changes no build or test reads as such
    (model_wiring, drop_unchanged); the API modules leave out the latter."""
    d = _decide(files, git, head_catalog_text, devkit_engines, engine_libs, repo, pull_request)
    if files:
        add_binary(d, files, repo, judged, git)
        deb = [f for f in files if DEB_INPUTS.match(f)]
        d.deb = bool(deb)
        if deb:
            d.reasons.append(f"{deb[0]}: a .deb input -> a pull request builds the Ubuntu 24.04 .debs")
        msi = [f for f in files if MSI_INPUTS.match(f)]
        d.msi = bool(msi)
        if msi:
            d.reasons.append(f"{msi[0]}: an MSI input -> a pull request smoke-tests its MSI")
        add_api_modules(d, [f for f in files if f not in d.inert])
    if files is None or "dll" not in d.devkit_areas:
        return d
    pin = [f for f in files if HRX_PIN.match(f) and not is_non_code(f)]
    if not pin:
        return d
    rest = [f for f in files if f not in pin and f not in d.inert]
    other = _decide(rest, git, head_catalog_text, devkit_engines, engine_libs, repo, pull_request)
    if not (other.devkit_families or any(DEVKIT_CI.match(f) or f.startswith("src/lib/xrt/") for f in rest)):
        d.devkit_runtimes = ("hrx",)
        d.reasons.append(f"{pin[0]}: the pinned HRX package, which only the HRX builds read, and nothing "
                         "else selects the dll area -> the HRX dev-kit engines alone are built and staged")
    return d


def _decide(files: Optional[list[str]], git: Optional[Git] = None,
           head_catalog_text: Optional[str] = None,
           devkit_engines: Optional[DevkitEngines] = None,
           engine_libs: Optional[frozenset] = None,
           repo: Optional[Path] = None, pull_request: bool = False) -> Decision:
    """The decision for a list of changed files (None: git could not tell).

    git supplies the changed lines and the base and head versions of the
    catalogs; without it those checks fall back as described inline.
    devkit_engines is the head engines.json; None reads the checkout's.
    engine_libs is engine_library_files' answer; None reads the checkout.
    pull_request: a pull request's change or its merge queue entry's,
    whose comment-only Python and dev-kit build timings count as no change
    (drop_unchanged) and whose model's wiring reaches that model's families
    alone (model_wiring); both need git, and every other event decides those
    files by their paths.
    """
    d = Decision(suites=None, pull_request=pull_request)
    if devkit_engines is None:
        devkit_engines = load_devkit_engines()
    if engine_libs is None:
        engine_libs = engine_library_files(devkit_engines)
    if files is None:
        d.asr_full = True
        d.source_build = True
        d.hipep = True
        d.hipep_full = True
        d.devkit_catalog = True
        d.devkit_areas = set(ALL_DEVKIT_AREAS)
        d.source_areas = set(ALL_DEVKIT_AREAS)
        d.devkit_families = every_engine_family(devkit_engines, head_catalog_text)
        d.bench_source = "changed files unknown"
        d.bench_selection = bench_select().unknown("changed files unknown")
        d.reasons.append("changed files unknown (new branch, shallow clone or force-push): "
                         "running everything, ASR set in full, every dev-kit area and engine family; "
                         "no dev-kit benches (the models cannot be picked: the nightly benches it)")
        return d
    if not files:
        # Tests more, as everywhere here, but no bench: the user's rule is to
        # bench only when engine or kernel source changed.
        d.source_build = True
        d.hipep = True
        d.hipep_full = True
        d.reasons.append("no changed files: running the tests anyway; no dev-kit benches")
        return d

    catalog = [f for f in files if DEVKIT_CATALOG.match(f)]
    if catalog:
        d.devkit_catalog = True
        d.reasons.append(f"{catalog[0]}{f' and {len(catalog) - 1} more' if len(catalog) > 1 else ''}: "
                         "read by the dev-kit catalog check (devkit-static)")

    bench_ci = [f for f in files if BENCH_CI.match(f)]
    if bench_ci:
        d.bench_ci = bench_ci
        files = [f for f in files if not BENCH_CI.match(f)]
        d.reasons.append(f"{len(bench_ci)} bench CI file(s), e.g. {bench_ci[0]}: Build and Test runs "
                         f"none of it for that alone (dispatch devkit-bench.yml on the branch to exercise it)")
        if not files:
            d.run_tests = False
            d.suites = set()
            d.reasons.append("bench CI only: product builds, NPU tests and dev-kit jobs skipped")
            return d

    files = drop_inert_model_info(d, files, git, head_catalog_text)
    if d.inert and not [f for f in files if not is_non_code(f)]:
        d.run_tests = False
        d.suites = set()
        d.reasons.append("nothing else changed: product builds, NPU tests and dev-kit jobs skipped")
        return d

    root = repo or REPO_ROOT
    unused = outside_build_and_test(files, root)
    outside = [f for f in files if f in unused and not is_non_code(f)]
    if outside:
        d.outside = outside
        files = [f for f in files if f not in unused]
        d.reasons.append(f"{len(outside)} file(s) no Build and Test job uses, e.g. {outside[0]}: "
                         "nothing built or tested for them here (OUTSIDE_BUILD_AND_TEST, or CI "
                         "outside build_and_test_closure)")
        if not [f for f in files if not is_non_code(f)]:
            d.run_tests = False
            d.suites = set()
            d.reasons.append("nothing else changed: product builds, NPU tests and dev-kit jobs skipped")
            return d

    # A pull request's comment-only Python and dev-kit build timings change
    # nothing a build or test reads (see ENGINE_SECONDS).
    if pull_request:
        unchanged = len(d.inert)
        files = drop_unchanged(d, files, git)
        if len(d.inert) > unchanged and not [f for f in files if not is_non_code(f)]:
            d.run_tests = False
            d.suites = set()
            d.reasons.append("nothing else changed: product builds, NPU tests and dev-kit jobs skipped")
            return d

    units = load_build_units(root)
    if any(
        (f.startswith("flm-dev-kit/aie2p-launchlib/") or "switches/" in f or f.endswith(".switches"))
        and not is_non_code(f)
        for f in files
    ):
        d.switch_arrival_canary = True
    bench = next((f for f in files if is_bench_source(f, units)), None)
    if bench is not None:
        d.bench_source = bench
        d.reasons.append(f"{bench}: dev-kit engine or kernel source")
    if bench is not None or MODEL_LIST in files:
        add_bench_selection(d, files, git, devkit_engines, root)

    # flm-dev-kit/ code selects dev-kit areas only; the product rules below
    # see the other files. Its documentation counts as nothing. The kernel
    # build image (DEVKIT_ONLY) is handled here too and selects no area.
    no_bitstream = [f for f in files if xclbin_no_bitstream(f, units)]
    if no_bitstream:
        d.devkit_catalog = True
        d.reasons.append(f"{no_bitstream[0]}{f' and {len(no_bitstream) - 1} more' if len(no_bitstream) > 1 else ''}"
                         ": kernel host program or route viewer, which no bitstream build reads "
                         "(XCLBIN_NO_BITSTREAM): no dev-kit area; devkit-static only")
    devkit = [f for f in files if (f.startswith(DEVKIT_ROOT) or devkit_only_areas(f) is not None)
              and not is_non_code(f) and f not in no_bitstream]
    for path in devkit:
        only = devkit_only_areas(path)
        if only is not None:
            new = only - d.devkit_areas
            d.devkit_areas |= only
            d.image_only.append(path)
            d.reasons.append(f"{path}: the kernel build image, which devkit-aie-image.yml builds and "
                             f"tests -> {', '.join(sorted(new)) or 'no dev-kit area'}")
            continue
        area = devkit_area(path)
        if area is None:
            if not d.devkit_areas >= ALL_DEVKIT_AREAS:
                d.reasons.append(f"{path} is in no dev-kit area: every dev-kit area")
            d.devkit_areas |= ALL_DEVKIT_AREAS
            d.source_areas |= ALL_DEVKIT_AREAS
            continue
        d.devkit_areas.add(area)
        if DEVKIT_DLL_NO_BUILD.match(path) or DEVKIT_XCLBIN_UNSTAGED.match(path):
            # Built (or compiled and run on its own), but nothing to stage,
            # and what DEVKIT_ALSO maps a directory to does not build it.
            continue
        d.source_areas.add(area)
        d.source_areas |= devkit_extra_areas(path)
        extra = devkit_extra_areas(path) - d.devkit_areas
        if extra:
            d.devkit_areas |= extra
            d.reasons.append(f"{path}: {area}, and built by {', '.join(sorted(extra))}")
    tree = [f for f in devkit if f not in d.image_only]
    if tree:
        d.reasons.append(f"{len(tree)} changed flm-dev-kit file(s), e.g. {tree[0]}: dev-kit areas "
                         f"{d.devkit_value() or 'none'}; no product build or suite for them")

    in_devkit = set(devkit) | set(no_bitstream)
    code = [f for f in files if not is_non_code(f) and f not in in_devkit]
    add_devkit_families(d, files, code, devkit_engines, git, engine_libs, head_catalog_text)
    d.suites = set()  # narrowed per file below; None once any file is unscoped
    if not code:
        d.run_tests = False
        if devkit or no_bitstream:
            d.reasons.append("no product code changed: product builds and NPU tests skipped")
        else:
            d.reasons.append(f"all {len(files)} changed file(s) are documentation or non-code")
        return d
    d.reasons.append(f"{len(code)} of {len(files)} changed file(s) are product code, e.g. {code[0]}")

    # Product files the dev kit builds from, and the CI the dev-kit jobs run,
    # also select dev-kit areas; their product rules below are unchanged. The
    # code that only decides what runs selects none (DECIDERS).
    chosen = set(d.devkit_areas)  # the areas something but the dev-kit CI selects
    for path in code:
        if DEVKIT_CI.match(path) and not (BUILD_ONLY.match(path) or GPU_ONLY.match(path)):
            if path == BUILD_AND_TEST and not bat_devkit_change(git):
                jobs = bat_jobs_changed(git)
                d.reasons.append(f"{path}: no dev-kit job changed"
                                 f"{' (only ' + ', '.join(jobs[:4]) + ('...' if len(jobs) > 4 else '') + ')' if jobs else ''}"
                                 ": no dev-kit area for it")
                continue
            d.devkit_ci.append(path)
            new = ALL_DEVKIT_AREAS - d.devkit_areas
            d.devkit_areas |= ALL_DEVKIT_AREAS
            if new:
                d.reasons.append(f"{path}: CI the dev-kit jobs run -> every dev-kit area, built to exercise "
                                 "it (nothing staged for it)")
            continue
        if DECIDERS.match(path):
            d.reasons.append(f"{path}: decides what runs, and no dev-kit job runs it (DECIDERS): no dev-kit "
                             "area for it")
            continue
        areas = devkit_from_product(path, engine_libs)
        if areas:
            new = areas - d.devkit_areas
            d.devkit_areas |= areas
            d.source_areas |= areas
            chosen |= areas
            if new:
                d.reasons.append(f"{path}: linked by the dev kit -> {', '.join(sorted(new))}")
    # The engine build CI (ENGINE_BUILD_CI: devkit-engines.yml, the
    # devkit-build-lib-* actions, the shard planner and its timings, the
    # symbol-clash check, the Windows dependencies) changes how every engine
    # builds: its flags reach every engine and its sharding only shows with
    # many of them, so it keeps the full build. The rest of the dev-kit CI
    # gets the smoke build.
    engine_ci = next((p for p in d.devkit_ci if ENGINE_BUILD_CI.match(p)), None)
    d.devkit_smoke = bool(d.devkit_ci) and "dll" not in chosen and engine_ci is None
    if engine_ci is not None and "dll" not in chosen:
        d.reasons.append(f"{engine_ci}: the engine build CI changes how every engine builds -> every engine "
                         "(ENGINE_BUILD_CI), no smoke build")
    if d.devkit_smoke:
        d.reasons.append("only the dev-kit CI selected the dll area: a smoke build (devkit_engines smoke: the "
                         "fastest engines, one job per XRT build and two shards per HRX build, assembled; the "
                         "nightly builds every one)")
    shipped = [f for f in code if SHIPPED_KERNEL.match(f)]
    if shipped and "xclbin" not in d.devkit_areas:
        d.devkit_areas.add("xclbin")
        d.xclbin_compare_only = True
        d.reasons.append(f"{shipped[0]}{f' and {len(shipped) - 1} more' if len(shipped) > 1 else ''}: "
                         "shipped kernel(s) -> xclbin, rebuilt from the dev kit to compare (nothing staged)")

    head_catalog = load_catalog(head_catalog_text)
    gpu_fams = gpu_families(head_catalog)
    d.gpu_smallest = gpu_smallest_models(head_catalog)
    xclbin_families = xclbin_folders(head_catalog)
    # The changed kernel files' outputs and the models that load them
    # (kernel_models), each model's engine by the head's engines.json.
    kernels = kernel_index(code, git, head_catalog, root, devkit_engines)
    tables = with_written_rows(family_tables(devkit_engines, head_catalog, git, root))
    # A pull request's edits of the shared files a model is wired in by,
    # read as that model's (see BUILTIN_BACKENDS).
    wired = model_wiring(d, code, git, head_catalog, devkit_engines, xclbin_families, tables,
                         root) if pull_request else {}

    source = next((f for f in code if reaches_source_build(f, root) and (f not in wired or wired[f].source)), None)
    if BUILD_AND_TEST in code:
        why = bat_source_change(git)
        if why:
            source = source or BUILD_AND_TEST
            d.reasons.append(f"{BUILD_AND_TEST}: {why}, on the models-from-source path")
        else:
            d.reasons.append(f"{BUILD_AND_TEST}: only jobs off the models-from-source path changed: no source "
                             "jobs for it")
    if source is not None:
        d.source_build = True
        d.reasons.append(f"{source}: built or loaded by the models-from-source and model-extension jobs")

    gpu_code = []
    for path in code:
        if BUILD_ONLY.match(path):
            d.build_only.append(path)
            d.reasons.append(f"{path}: packaged or checks a package, which no NPU or GPU test "
                             "observes: packages build, no suite for it")
            continue
        if path in wired:
            add_wiring(d, path, wired[path], head_catalog, gpu_fams)
            continue
        hit = None if SHARED_TESTS.match(path) else engine_families(path, xclbin_families, tables)
        if hit is None:
            hit = next(((why, fams) for why, pattern, fams in SUBSYSTEMS
                        if re.match(pattern, path)), None)
        if GPU_ONLY.match(path):
            gpu_code.append(path)
            if hit is None:
                continue
        if hit and hit[1]:
            add_family_hit(d, path, hit, kernels=kernels)
            d.gpu_path_families |= gpu_path_hit(path, hit, gpu_fams)
            if GPU_FRONTEND.match(path) and (gpu_fams is None or gpu_fams & set(hit[1])):
                d.reach_hipep(f"{path}: {hit[0]} also runs oga-hipep models,"
                              " which Test Windows HIPEP tests")

        # Which suites this file can affect.
        scope = None
        test_scoped = False
        for pattern, names in TEST_SCOPES:
            m = re.match(pattern, path)
            if m:
                test_scoped = True
                scope = names if names is not None else (
                    {m.group(1)} if m.group(1) in SUITES else None)
                break
        # families_only: a file reaches only the families it names when its
        # suites come from those families (engine or frontend code, an engine
        # library); a test, harness or ASR file, or one no family owns, can
        # affect any model its suites run, and runs a panel on a pull request
        # (add_panel; of its kind, UNCONFINE_KINDS). The catalog files are
        # judged by their entries (add_catalog_files), oga-hipep-only code by
        # its job.
        if path not in (MODEL_LIST, MODEL_INFO) and not (GPU_ONLY.match(path) and not (hit and hit[1])):
            if test_scoped:
                d.unconfine(f"{path} changes tests or the harness", "tests")
                add_panel(d, path)
            elif ASR_ONLY.match(path):
                d.unconfine(f"{path} is speech code the whole ASR set tests", "speech")
                add_panel(d, path)
            elif not (hit and hit[1]):
                d.unconfine(f"{path} belongs to no model family",
                            "tests" if NPU_TEST_HARNESS.match(path) else "shared")
                add_panel(d, path)
        for name in sorted(scope or ()):
            new = set(SUITE_FAMILIES.get(name, ())) - d.families
            if new:
                d.families |= new
                d.reasons.append(f"{path}: the {name} suite lists no pr model -> {', '.join(sorted(new))}")
        if scope and scope & GPU_SUITES and not EXTENSION_TESTS.match(path):
            d.reach_hipep(f"{path}: tests the {', '.join(sorted(scope & GPU_SUITES))} suite,"
                          " which Test Windows HIPEP runs")
        if scope:
            scope = scope - GPU_ONLY_SUITES
        if scope is None and ASR_ONLY.match(path):
            scope = {"asr"}
        if scope is None and hit and hit[1]:
            scope = family_suites(hit[1], head_catalog)
        if scope is None and path not in (MODEL_LIST, MODEL_INFO):
            d.all_suites(path, hit[0] if hit else "")
        elif scope is not None:
            d.add_suites(scope)
    if gpu_code:
        more = f" and {len(gpu_code) - 1} more" if len(gpu_code) > 1 else ""
        d.reach_hipep(f"{gpu_code[0]}{more}: oga-hipep backend, which Test Windows HIPEP tests")
    d.gpu_backend_code = any(GPU_BACKEND_CODE.match(f) for f in code)
    d.gpu_suite_change = any(gpu_suite_test(f) for f in code)
    shared_gpu = [f for f in code if HIPEP_SHARED.match(f) and f not in wired]
    if BUILD_AND_TEST in code:
        why = bat_hipep_change(git)
        if why:
            shared_gpu.append(BUILD_AND_TEST)
            d.reasons.append(f"{BUILD_AND_TEST}: {why}, on Test Windows HIPEP's path")
        else:
            d.reasons.append(f"{BUILD_AND_TEST}: only jobs off Test Windows HIPEP's path changed: no HIPEP for it")
    if shared_gpu:
        more = f" and {len(shared_gpu) - 1} more" if len(shared_gpu) > 1 else ""
        d.reach_hipep(f"{shared_gpu[0]}{more}: shared code or CI on the oga-hipep path (HIPEP_SHARED), "
                      "which Test Windows HIPEP tests")

    add_catalog_files(d, code, git, head_catalog_text, head_catalog)
    drop_unlisted_families(d, head_catalog)
    add_unread_wiring(d, code, wired, tables, head_catalog)
    add_asr(d, [f for f in code if ASR_ONLY.match(f)], [f for f in code if ASR_SHARED.match(f)], git)
    return d


# On a pull request, a change that reaches beyond the families it names runs
# a panel of small models in every product test job's chat suite (panel,
# npu_test plan.py PANELS), not the pr tier's one model of every family:
# code no family owns (the server, the chat formats every model's output is
# parsed by, the NPU runtime, the AutoModel glue, the engines' shared
# units), the tests and harness, speech code. The server panel holds one
# small model of each output format and kind of model; HTTP_PANEL, the HTTP
# plumbing alone, which no model's format reaches, runs one (http). What
# only other models would show (a family's template, a large model's
# buffers) is the nightly's to find, whose full tier tests every family: the
# merge queue runs the pull request's panel (Decision.pr_selection), and a
# push to main the queue tested runs no NPU test job. The dev-kit engines
# a change rebuilds all of (the HRX pin, a library the engines link, shared
# engine code) are staged all the same; devkit_stage.py loads no extra model
# for them when the jobs run a panel (--panel). A model change, one that
# touches model families and reaches beyond them through code no family owns
# alone (a model's pull request that fixes the chat template engine for its
# template, say), runs the stand-in panel instead (model): one model for that
# code beside the touched families and the new models, and no other suite's
# fixed models (Decision.model_panel). Not when some of that code is the HTTP
# plumbing, these four headers, which every request goes through (which
# routes take the NPU queue, the error bodies): with the http and server
# panels the suites run their fixed models for it, the serving suite's
# among them, and with the stand-in none, so beside a model change it keeps
# http when it is the only such code, and server beside other code no family
# owns. These four only: the rest of the server code the serving suite tests
# (the queue and its 503 in server.cpp and accelerator_queue.hpp, the
# /api/cancel route in server_routes.cpp, /v1/models and the model switch in
# rest_handler.cpp) is shared code like any other, which beside a model
# change runs the stand-in and no serving case; the nightly tests it.
HTTP_PANEL = re.compile(r"^src/server/(http_guard\.hpp|http_server\.hpp|error_model\.hpp"
                        r"|openai_response_id\.hpp)$")

# Why a changed product file reaches beyond the families it names
# (Decision.unconfine, unconfined_kinds; ci_select.py says the same of the
# files its manifest rules give the same reach): "shared", code no model
# family owns; "tests", the tests or the harness (TEST_SCOPES,
# NPU_TEST_HARNESS), which can change what any model's cases check;
# "speech", speech code the whole ASR set tests (ASR_ONLY; a speech family's
# wiring, add_wiring, and beside a family speech code serves that the change
# touches, a registry or link-list edit not read as wiring,
# add_unread_wiring). Beside the families a pull request touches, "shared"
# files alone give the stand-in panel (model_panel), none of them the HTTP
# plumbing (HTTP_PANEL), which keeps "http" or "server"; any other kind keeps
# the server panel.
UNCONFINE_KINDS = ("shared", "tests", "speech")


def add_panel(d: Decision, path: str) -> None:
    """A changed file that reaches beyond the families it names (code no
    family owns, the tests and harness, speech code): the panel it runs,
    http for the HTTP plumbing (HTTP_PANEL), server for anything else."""
    d.panel_kinds.add("http" if HTTP_PANEL.match(path) else "server")


def add_catalog_files(d: Decision, code: list[str], git: Optional[Git], head_catalog_text: Optional[str],
                      head_catalog: dict[str, dict]) -> None:
    """What a change to the catalog files among the changed product files
    selects: the families, oga-hipep entries and new weights of the entries
    it changed (model_list.json, model_info.json), or every suite when the
    two sides cannot be compared. ci_select.py calls it too."""
    if MODEL_LIST in code:
        base_text = git.show("base", MODEL_LIST) if git else None
        base = load_catalog(base_text)
        if git is None or not base or not head_catalog:
            d.reasons.append(f"{MODEL_LIST} changed but cannot be compared; no family added for it")
            d.all_suites(MODEL_LIST)
            d.tier_block = d.tier_block or MODEL_LIST
            d.reach_hipep(f"{MODEL_LIST}: its oga-hipep entries may have changed too", full=True)
        else:
            fields = catalog_fields_diff(base_text, head_catalog_text)
            if fields:
                d.reasons.append(f"{MODEL_LIST}: {', '.join(fields)} changed, outside its model entries")
                d.all_suites(MODEL_LIST)
                d.tier_block = d.tier_block or MODEL_LIST  # fields every model reads
                d.reach_hipep(f"{MODEL_LIST}: those fields serve its oga-hipep entries too", full=True)
            add_catalog_change(d, MODEL_LIST, *catalog_diff(base, head_catalog), head_catalog,
                               "no family (top-level fields only)")
            d.edited_models |= {mid for mid, entry in head_catalog.items() if mid in base and base[mid] != entry}
            d.add_new_downloads(MODEL_LIST, *new_downloads(base, head_catalog), head_catalog)
            moved = moved_onto_gpu(base, head_catalog)
            if moved:
                d.gpu_models |= set(moved)
                d.reasons.append(f"{MODEL_LIST}: moved onto the oga-hipep backend, tested whatever "
                                 "their size: " + ", ".join(moved))
    if MODEL_INFO in code:
        diff = None
        if git:
            diff = model_info_diff(git.show("base", MODEL_INFO), git.show("head", MODEL_INFO),
                                   [load_catalog(git.show("base", MODEL_LIST)), head_catalog])
        if diff is None:
            d.reasons.append(f"{MODEL_INFO} changed but cannot be compared; no family added for it")
            d.all_suites(MODEL_INFO)
            d.tier_block = d.tier_block or MODEL_INFO
            d.reach_hipep(f"{MODEL_INFO}: its oga-hipep entries may have changed too", full=True)
        else:
            fams, gpu, ids = diff
            add_catalog_change(d, MODEL_INFO, fams, gpu, head_catalog, "no family")
            d.add_new_downloads(MODEL_INFO, *split_downloads(ids, head_catalog), head_catalog)


def drop_unlisted_families(d: Decision, head_catalog: dict[str, dict]) -> None:
    """A family the head catalog lacks (removed, or never listed) has no
    model the plan could run."""
    if head_catalog:
        known = {family_of(e) for e in head_catalog.values()}
        gone = (d.families | d.frontend_families | d.code_families | d.kernel_families()) - known
        if gone:
            d.families -= gone
            d.frontend_families -= gone
            d.code_families -= gone
            d.kernel_models = {m: family for m, family in d.kernel_models.items() if family not in gone}
            d.reasons.append(f"not in the head catalog, so not tested: {', '.join(sorted(gone))}")


def add_asr(d: Decision, asr: list[str], shared: list[str], git: Optional[Git]) -> None:
    """asr_full for the changed speech-only files (asr), or for the shared
    server files (shared) when a changed line of theirs is about audio or
    speech, or cannot be read."""
    if asr:
        d.asr_full = True
        d.reasons.append(f"ASR-only file(s) changed, e.g. {asr[0]}: whole ASR set")
    elif shared:
        lines = git.changed_lines(shared) if git else None
        if lines is None:
            d.asr_full = True
            d.reasons.append(f"{', '.join(shared)} changed and the lines cannot be read: whole ASR set")
        else:
            words = [l for l in lines.splitlines() if ASR_WORDS.search(l)]
            if words:
                d.asr_full = True
                d.reasons.append(f"changed lines in {', '.join(shared)} mention audio or speech: "
                                 f"{words[0][:100]}")
            else:
                d.reasons.append(f"{', '.join(shared)} changed, but no changed line is about audio")


def after_swap(d: Decision, git, head_catalog_text: Optional[str],
               engines: Optional[DevkitEngines], repo: Path = REPO_ROOT, decide_fn=None) -> None:
    """A push after a swap commit (a review fix, a merge of main): the
    base...head diff still holds the dev-kit source the swap came from, but
    when nothing a dev-kit build reads changed since the newest swap commit
    (decide() on the files changed since then stages nothing), staging again
    would rebuild bytes that differ from the swapped ones (kernel builds and
    Windows DLLs are not byte-reproducible) and ask for another swap. A swap
    commit that does not verify fails devkit_swap.py check, which keeps its
    binaries out whatever this says. decide_fn decides the files changed
    since the swap: decide by default (ci_select.py passes its own)."""
    swap = git.last_swap()
    if not swap:
        return
    files = git.files_since(swap)
    if files is None:
        return
    since = (decide_fn or decide)(files, None, head_catalog_text, engines,
                                  engine_library_files(engines, repo), repo)
    if not since.devkit_stage():
        d.keep_swap(swap, since)
    elif since.devkit_runtimes == ("hrx",) and d.devkit_runtimes != ("hrx",):
        # Only the HRX pin (and nothing an XRT build reads) changed since the
        # swap: its XRT libraries stay what its run tested.
        d.devkit_runtimes = ("hrx",)
        d.reasons.append(f"since swap commit {swap[:10]} only the HRX pin changed for the XRT builds: "
                         "the HRX dev-kit engines alone are rebuilt and staged")


# ---------------------------------------------------------------------------
# The Test models line. A pull request's author may write, anywhere in its
# description,
#
#     Test models: qwen3.5-dflash2:9b, qwen3.5:2b
#
# and the pull request's Build and Test runs, and its merge queue entry's,
# then test exactly those catalog models and the ones the change adds or
# gives new weights (new_models, hipep_models: added to the list, so new
# weights never go untested), in the suites the change reaches. The test
# jobs take them as their models and as required models (npu_test run.py
# --models and --required-models: in every suite of their kind the run
# selects, a chat model in chat, prefix_cache and api, an audio model in
# asr too, a decision model in decision), and every other input that adds
# models is left out: the families in full or one model each, the kernel
# picks, the panels and families_only, devkit-stage's selection, the HIPEP
# smoke test, the models-from-source jobs' own models and the benches'
# picks. A test job none of whose models the list names tests nothing, and
# passes. The builds, the dev-kit builds, the staging and the swap are as
# without the line, so the listed models run on the staged binaries. This
# file still decides the usual selection, and reports what of it no listed
# model covers (models_line_report): in the changes job's summary, and in
# the pull request's Test models comment, which test-models-comment.yml
# posts from that report and devkit-stage's (devkit_stage.py --test-models:
# the kernels it stages, and the suites and engines that adds). Without a
# line every output is as it was and the test_models ones are empty.
#
# In the api suite, several models of one family on a line would each run
# its whole contract, about 230 cases, mostly the same ones (#1726's four
# gemma4e and draft models: 23 to 26 minutes of each XRT job). So the XRT
# test jobs, which run api, run the whole contract on the first model of
# each family on the line that the job runs, and on each later one the
# core cases, those sensitive to the job and every case of the modules the
# change edits (one of the nightly's api list, whose every case runs
# within a day, runs the response shape module and the edited ones), draft
# models aside (a base_model: each pairs a target of its own with its
# drafter, in any draft family, TWO_DRAFTER_FAMILIES' too): npu_test
# plan.py API_LINE_FULL_MARK, from test_models_api. The order is the
# author's: list first the model the change targets. A model the line
# marks "(full api)" keeps the whole contract wherever it stands,
#
#     Test models: qwen3.5:2b, qwen3.5:4b (full api), qwen3.5:9b (full api)
#
# (#1708 listed 2b first and fixed 4b and 9b), and so does one the change
# adds, gives new weights or whose catalog entry it edits
# (models_full_api). Every other suite tests each listed model as before.
# The report names, family by family, the models that run the whole
# contract and the capped ones (line_api_table), and so do the changes
# job's log and a notice it prints for each such family, which the run's
# checks show while its test jobs still run (the comment waits for the
# whole run); each then says, in one line, how to keep a later model's
# whole contract: "(full api)" after it, shown on the run's own line
# (FULL_API_HOW, full_api_how).
# --api-line-cap off (the repository variable CI_API_LINE_CAP) turns the
# cap off: test_models_api is empty and every listed model runs the whole
# contract, as before.
#
# The changes job reads the description through the API when the run starts
# (a re-run replays the event that started the run, and the event's copy of
# the description is the old one), into a file (--pr-body-file): it is
# anyone's text, so it never reaches a command line or an expression. A line
# counts whatever its markdown decoration (a list bullet, a quote, bold,
# italics, code: TEST_MODELS_LINE) and the case of its key, unless it is in
# an HTML comment or a code block, which do not show as text: a fenced one,
# whatever the fence's indentation or quote, or an indented one, four spaces
# in after a blank line (a list item's paragraph indented as much counts as
# code too: models_line_tags errs on the side of no line, the usual
# selection). Its tags are split on commas and white space and stripped of
# the punctuation around them; "(full api)" after a tag marks it
# (TEST_MODELS_FULL_API), and one after no tag is an error. Every such line
# counts, in order, without repeats (a tag marked once is marked). The
# changes job of every pull request and merge queue entry reads
# the description, line or none, so reading it takes time linear in its
# length, whatever it holds. Each tag must be a model of the head's
# src/model_list.json (whatever its case) that a test runner runs (an NPU
# entry for a runner's platform, RUNNER_PLATFORMS, or an oga-hipep one), and
# a line must name one: otherwise the changes job fails, naming the tag and
# the catalog models closest to it (ModelsLineError).
#
# A merge queue entry tests the list its description names when the entry
# runs, and an edit of the description starts no run and keeps the
# approvals, so a list edited after the pull request's run would first be
# tested in the queue. The Test models comment therefore records the list
# each pull request run tested (TEST_MODELS_RECORD: the run, and its attempt
# that completed), and an entry with a list waits for the record of its
# pull request's last run on its head and fails when there is none or the
# lists differ, in their order or their (full api) marks too, which pick
# what api runs on each model (--test-models-guard, models_line_guard). A
# verified dev-kit swap's run tests nothing and records the list of the run
# whose verdict it carries.
#
# The line: quote markers, a list bullet, then decoration (bold, italics,
# code, strike-through) and white space around the key and its colon. A run
# of decoration starts with a decoration character, so no two parts of the
# pattern can take the same text and a line is matched in time linear in its
# length. (A nested (?:[*_`~]+[ \t]*)* tried every split of such a run: a
# separator of 40 underscores took hours.) The key in any case of ASCII.
TEST_MODELS_LINE = re.compile(
    r"^[ \t]*(?:>[ \t]*)*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+)?(?:[*_`~][*_`~ \t]*)?"
    r"test[ \t]+models[*_`~ \t]*:(?P<rest>.*)$", re.IGNORECASE | re.ASCII)
# What does not show as text: an HTML comment (to its end, or to the
# description's when it has none), and a code block's lines
# (models_line_tags): after a line's quote markers (TEST_MODELS_QUOTES) and
# indentation (TEST_MODELS_INDENT), a code fence (TEST_MODELS_FENCE: its
# marker, then its info string, which has no backtick after a backtick
# fence's).
TEST_MODELS_HIDDEN = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
TEST_MODELS_QUOTES = re.compile(r"(?:[ \t]*>)*")
TEST_MODELS_INDENT = re.compile(r"[ \t]*")
TEST_MODELS_FENCE = re.compile(r"(`{3,}|~{3,})(.*)")
TEST_MODELS_SPLIT = re.compile(r"[,\s]+")
# A tag: a token from its first letter or digit to its last, without the
# punctuation around it (a quote, brackets, a full stop).
TEST_MODELS_TAG = re.compile(r"[A-Za-z0-9](?:.*[A-Za-z0-9])?")
# The mark of a tag whose model keeps the whole api contract wherever it
# stands on the line: "(full api)" after it, in any case, with white space,
# a hyphen or an underscore (or nothing) between the words. Each part of
# the pattern takes a character no other part next to it does, so a line
# is split by it in time linear in its length. FULL_API_MARK is how
# test_models_list, test_models_api and the comment's record write it
# after the model (npu_test plan.py API_LINE_FULL_MARK; test_models_line.py
# keeps the two equal): no model id has a "+" (MODEL_ID).
TEST_MODELS_FULL_API = re.compile(r"\(\s*full[\s_-]*api\s*\)", re.IGNORECASE | re.ASCII)
FULL_API_MARK = "+api"
# How many unknown tags a message names (the rest are counted).
TEST_MODELS_SHOWN = 10
# The models-from-source jobs' own models (build-and-test.yml
# test-lin-source-portable and test-win-source; test_changes.py keeps the
# two equal), and the model-extension jobs' model, the extension's own
# (src/test/model_extension_gemma4e), which no catalog lists and so no line
# can name: those jobs test nothing with a line.
SOURCE_TEST_MODELS = ("gemma4-it:e2b", "gemma4-it:e4b")
EXTENSION_TEST_MODEL = "gemma4-open-it:e2b"
# npu_test plan.py PANELS, whose models a panel's chat suite runs (this file
# cannot import npu_test, as one_kernel_model_per_family says;
# test_models_line.py keeps the two equal).
PANEL_MODELS = {"server": ("qwen3:0.6b", "qwen3.5:0.8b", "lfm3:1.7b", "gemma4-it:e2b"),
                "http": ("qwen3:0.6b",), "model": ("qwen3:0.6b",)}
# The models each suite besides chat runs of its own on a pull request's pr
# tier that is not families_only, as npu_test plan.py's Plan.suite gives
# them with no family touched and no model required (fixed_suite_models;
# test_models_line.py checks it against Plan): SUITE_MODELS' pr lists, the
# api suite's by OS (API_PR_BY_OS: Linux's, then Windows'), and the asr
# suite's two (whisper's, then asr_chat's). With the server or http panel
# asr_chat runs gemma4-it:e2b alone (PANEL_ASR_CHAT) unless the change
# reaches speech code (asr_full), which adds PANEL_ASR_SPEECH
# (ASR_CHAT_SPEECH); the stand-in panel (model) runs its model in api and
# prefix_cache (STAND_IN_SUITES) and no other suite's own models.
SUITE_PR_MODELS = {
    "serving": ("qwen3:0.6b", "llama3.2:1b"),
    "prefix_cache": ("qwen3:0.6b", "gemma4-it:e2b"),
    "api": ("gemma4-it:e2b", "qwen3:0.6b"),
    "embedding": ("embed-gemma:300m",),
    "rerank": (),
    "decision": ("d3:lite", "d1-omni:600m"),
    "asr": ("whisper-v3:turbo", "gemma4-it:e2b", "gemma4-it:e4b", "gemma4-it:12b"),
    "shutdown": (),
}
PANEL_ASR_SPEECH = ("gemma4-it:e4b", "gemma4-it:12b")
STAND_IN_SUITES = ("api", "prefix_cache")
# npu_test plan.py SUITE_MODELS["api"]["full"], the nightly's api list, whose
# every case runs within a day: a Test models line's later model of a family
# among them runs only the response shape module and the edited ones in
# api, any other its core cases (line_api_table; test_models_line.py keeps
# the two equal).
NIGHTLY_API_MODELS = ("qwen3:0.6b", "qwen3:4b", "qwen3-it:4b", "gemma4-it:e2b", "qwen3.5:2b",
                      "llama3.2:3b", "gpt-oss:20b", "lfm2.5-tk:1.2b", "qwen2.5-it:3b")
# The draft package of a family of two kinds of drafter
# (TWO_DRAFTER_FAMILIES) that holds this is an MTP assistant
# (load_mtp_assistant); one without it, a DFlash draft (drafter_kind).
MTP_DRAFT_FILE = "mtp_weight.q4nx"
# The Test models comment (test-models-comment.yml): its first line, by which
# it is found, the account that writes it, and the record of the list the
# pull request run it reports tested, on a line of its own: the run and
# the attempt of it that completed (a re-run of failed jobs is the same
# run's next attempt, and keeps the changes job that read the line), and
# the models in the line's order, each it marks (full api) followed by
# FULL_API_MARK (test_models_list), none for a run with no line. A run that
# tested nothing for a verified dev-kit swap (swap_verified) records the
# list of the run whose verdict it carries, the previous record's
# (models_line_comment).
TEST_MODELS_MARKER = "<!-- flm-test-models -->"
TEST_MODELS_BOT = "github-actions[bot]"
TEST_MODELS_RECORD = re.compile(r"^<!-- flm-test-models-record head=([0-9a-f]{40}) run=([0-9]+) "
                                r"attempt=([0-9]+) models=([A-Za-z0-9._:,+-]*) -->$", re.MULTILINE)
# How long a merge queue entry waits for the record of its pull request's
# last run on its head (posted when that run completes), and how often it
# looks.
TEST_MODELS_WAIT = 600
TEST_MODELS_PAUSE = 20
# What a report may hold (check_models_report: it is a pull request
# run's artifact, anyone's): model ids, and the names of families, kernel
# outputs (one space at most: "blob <id>"), engines, files and panels.
# Whole strings only (re.fullmatch: a $ would let a final newline through,
# and with it a table row or a link of the artifact's own).
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}:[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
REPORT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,199}(?: [A-Za-z0-9._:/+-]{1,199})?")
TEST_MODELS_JOBS = ("npu", "hipep", "source", "bench")
# What a list can leave untested (models_line_report's items): what the
# reach is, and what the usual selection runs for it ({via}: render_item).
# render_models_report makes one row of the items with the same what and
# subject (a family both one model of which runs and whose engine is
# rebuilt).
TEST_MODELS_KINDS = {
    "family": ("family", "every model of it runs: the change edits its catalog entries, a changed test's suite "
                         "needs it, or it is a draft family of two kinds of drafter, which one model of each kind "
                         "covers"),
    "entry": ("catalog entry", "the change edits it: every model of its family runs, it among them"),
    "one-model": ("family", "the change reaches it through code every model of it runs (its frontend or "
                            "engine): one model of it runs"),
    "kernel": ("changed kernel", "the smallest model that loads it runs{via}"),
    "kernel-family": ("changed kernels of family", "their build outputs cannot be told: one model of the "
                                                   "family runs"),
    "engine": ("family", "the dev-kit engines it runs are rebuilt from changed source and staged into the "
                         "product builds{via}: one model of it runs"),
    "panel": ("panel", "code no model family owns changed{via}: the chat suite runs the panel's models"),
    "suite": ("suite", "the change selects it, and it runs its own models{via}"),
    "tier": ("the pr tier", "the change reaches beyond the families it names{via}: the chat suite runs one model "
                            "of every engine family"),
    "hipep": ("Test Windows HIPEP", "the change reaches the oga-hipep backend: its smoke test runs (the smoke "
                                    "model, and the smallest model of each oga-hipep family the change touches)"),
    "hipep-panel": ("Test Windows HIPEP", "the change reaches the oga-hipep backend in a way not known file by "
                                          "file: its whole GPU panel runs"),
    "source": ("the models-from-source jobs", "the change reaches the Gemma4e engine built from source: they test "
                                              "their models"),
    "extension": ("the model-extension jobs", "they test the extension's own model, which no catalog lists and a "
                                              "Test models line cannot name: with the line they test nothing"),
    "staged-kernel": ("staged kernel", "a dev-kit kernel staged into the product builds: the smallest model "
                                       "that loads it runs{via}"),
    "staged-kernel-family": ("staged kernels of family", "their build outputs cannot be told: one model of the "
                                                         "family runs"),
    "untested": ("listed model", "{via}"),
}
# An untested listed model's why (its via).
TEST_MODELS_UNTESTED = {
    "hipep": "the change does not reach Test Windows HIPEP, the only job that runs an oga-hipep model",
    "npu": "the change runs no NPU suite, so no NPU test job runs it",
    "kind": "no suite the change selects runs a model of its kind, so no NPU test job loads it",
}
# What a line CI cannot use is (ModelsLineError.kind), as the comment says it.
TEST_MODELS_ERRORS = {
    "unknown": "a tag of it is no model of src/model_list.json",
    "unrunnable": "a model of it runs on no NPU a test runner has",
    "empty": "a line of it names no model",
    "mark": "a (full api) mark of it follows no model",
}


class ModelsLineError(ConfigError):
    """A Test models line CI cannot use: its kind (TEST_MODELS_ERRORS) and
    the catalog models closest to its unknown tags, for the report; the
    message names the tags themselves."""

    def __init__(self, message: str, kind: str, suggestions: Iterable[str] = ()):
        super().__init__(message)
        self.kind = kind
        self.suggestions = list(suggestions)


def shown_tag(tag: str) -> str:
    """A tag as a message may show it: anyone wrote it."""
    return re.sub(r"[^A-Za-z0-9._:+-]", "?", tag)[:60]


def markdown_line(line: str) -> tuple[bool, int, str]:
    """A description line as models_line_tags reads its block: whether
    quote markers start it, how far its text is indented after them (in
    columns, a tab to the next multiple of four, less the one space a quote
    marker takes), and that text."""
    quotes = TEST_MODELS_QUOTES.match(line).end()
    indent = TEST_MODELS_INDENT.match(line, quotes).end()
    columns = 0
    for char in line[quotes:indent]:
        columns += 4 - columns % 4 if char == "\t" else 1
    return quotes > 0, max(columns - 1, 0) if quotes else columns, line[indent:]


def models_line_tags(body: str) -> Optional[list]:
    """The tags of a description's Test models lines, in order, without
    repeats; None when it has none (models_line_marked_tags, without the
    marks)."""
    items = models_line_marked_tags(body)
    return None if items is None else [tag for tag, _ in items]


def models_line_marked_tags(body: str) -> Optional[list]:
    """The tags of a description's Test models lines (TEST_MODELS_LINE), in
    order, without repeats, each with whether a "(full api)" after it marks
    it (TEST_MODELS_FULL_API; at any of its places): [(tag, marked)]; None
    when it has none. A line that names none, or a mark that follows no tag
    of its line, raises ModelsLineError. A line in an HTML comment or a code
    block does not count. Code is a fenced block (TEST_MODELS_FENCE, at any
    indentation and after quote markers; a block a quote opened ends with
    the quote, at a line without markers; a closing fence is the opening
    one's kind and at least its length, indented at most three columns
    further), or a line indented four columns or more after a blank line or
    another such line, which is CommonMark's indented code block outside a
    list, and a list item's paragraph inside one: this reads it as code
    too, and so no line, the usual selection, rather than a line its author
    did not mean. Linear in the length of the body (TEST_MODELS_LINE,
    TEST_MODELS_FULL_API)."""
    text = body.replace("\r\n", "\n").replace("\r", "\n")
    text = TEST_MODELS_HIDDEN.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    rests: list = []
    # The open fence's marker, whether a quote holds it, and its indentation.
    fence, fence_quoted, fence_columns = "", False, 0
    # In an indented code block; after a blank line (or at the top).
    code, blank = False, True
    for line in text.split("\n"):
        quoted, columns, rest = markdown_line(line)
        mark = TEST_MODELS_FENCE.match(rest)
        if fence:
            if fence_quoted and not quoted:
                fence = ""
            else:
                if (mark and mark.group(1)[0] == fence[0] and len(mark.group(1)) >= len(fence)
                        and not mark.group(2).strip() and columns <= fence_columns + 3):
                    fence, blank = "", True
                continue
        if not rest:
            blank = True
            continue
        if columns >= 4 and (code or blank):
            code, blank = True, False
            continue
        code = blank = False
        if mark and not (mark.group(1)[0] == "`" and "`" in mark.group(2)):
            fence, fence_quoted, fence_columns = mark.group(1), quoted, columns
            continue
        m = TEST_MODELS_LINE.match(line)
        if m:
            rests.append(m.group("rest"))
    if not rests:
        return None
    items: dict = {}
    for rest in rests:
        found: list = []
        # The text between the marks: each mark is the last tag's before it.
        pieces = TEST_MODELS_FULL_API.split(rest)
        for i, piece in enumerate(pieces):
            tags = [m.group(0) for m in (TEST_MODELS_TAG.search(token) for token in TEST_MODELS_SPLIT.split(piece))
                    if m]
            followed = i < len(pieces) - 1
            if followed and not tags:
                raise ModelsLineError("Test models: a \"(full api)\" of the description follows no model on its "
                                      "line; write it after the model whose whole api contract runs, as in \"Test "
                                      "models: qwen3.5:2b, qwen3.5:4b (full api)\"", "mark")
            found += [(tag, followed and n == len(tags) - 1) for n, tag in enumerate(tags)]
        if not found:
            raise ModelsLineError("Test models: a line of the description names no model; write "
                                  "\"Test models: <model>, <model>\" with models of src/model_list.json, or "
                                  "delete the line for the usual selection", "empty")
        for tag, mark in found:
            items[tag] = items.get(tag, False) or mark
    return list(items.items())


def check_line_models(tags: list, catalog: dict[str, dict]) -> list:
    """The catalog models the tags name (a tag matches a model id whatever
    its case), in order, without repeats. ModelsLineError when a tag names
    no model of the head catalog (with the closest ones, difflib, for the
    first TEST_MODELS_SHOWN of them, which the message names) or one no test
    runner runs (an NPU entry of another platform only)."""
    lower = {m.lower(): m for m in catalog}
    npu, gpu = split_downloads(catalog, catalog)
    runnable = set(npu) | set(gpu)
    out, unknown, unrunnable, close = [], [], [], []
    missing = 0
    for tag in tags:
        model = tag if tag in catalog else lower.get(tag.lower())
        if model is None:
            missing += 1
            if missing > TEST_MODELS_SHOWN:
                continue
            near = difflib.get_close_matches(tag.lower(), sorted(catalog), n=3, cutoff=0.6)
            close += [m for m in near if m not in close]
            unknown.append(f"`{shown_tag(tag)}`" + (f" (closest: {', '.join(near)})" if near else ""))
        elif model not in runnable:
            platforms = ", ".join(str(p) for p in catalog[model].get("supported_platforms") or [])
            unrunnable.append(f"`{model}` (supported_platforms: {platforms})")
        elif model not in out:
            out.append(model)
    if unknown:
        more = f"; and {missing - len(unknown)} more" if missing > len(unknown) else ""
        raise ModelsLineError(f"Test models: no model of {MODEL_LIST} is " + "; ".join(unknown) + more
                              + ": fix the line in the description (or delete it for the usual selection) and "
                              "re-run", "unknown", close)
    if unrunnable:
        raise ModelsLineError("Test models: no test runner's NPU runs " + "; ".join(unrunnable)
                              + f" (a runner has {', '.join(sorted(RUNNER_PLATFORMS))}): no job can test it; take it "
                              "off the line", "unrunnable")
    return out


def apply_models_line(d: Decision, body: Optional[str], head_catalog_text: Optional[str]) -> None:
    """The pull request's Test models line (see TEST_MODELS_LINE), body its
    description as the API gave it (None: not read), on a pull request or
    its merge queue entry (Decision.pr_selection): d.test_models, the
    catalog models it names, d.test_gpu, those of them the oga-hipep
    backend runs, and d.test_full_api, those it marks "(full api)". Nothing
    without a line or off those events. Raises ModelsLineError for a line
    CI cannot use. After the event and the swap commit are known: main and
    ci_select.py's finish call it alike, so the two selectors agree."""
    if body is None or not d.pr_selection():
        return
    items = models_line_marked_tags(body)
    if items is None:
        return
    catalog = load_catalog(head_catalog_text)
    models = check_line_models([tag for tag, _ in items], catalog)
    lower = {m.lower(): m for m in catalog}
    full = {tag if tag in catalog else lower[tag.lower()] for tag, mark in items if mark}
    d.test_models = models
    d.test_gpu = [m for m in models if runs_on_gpu(m, catalog[m])]
    d.test_full_api = [m for m in models if m in full]
    added = d.models_added()
    d.reasons.append("the description's Test models line names " + shown_tokens(d.models_line())
                     + (f", and {', '.join(added)} come{'s' if len(added) == 1 else ''} with new weights"
                        if added else "")
                     + ": every test job tests those of them it runs, as its models and required models, and "
                       "nothing else (test_models), "
                     + ("but in api the later models of a family run a part of its contract (test_models_api)"
                        if d.api_line_cap else
                        "every case of api too (the api line cap is off: --api-line-cap, CI_API_LINE_CAP)")
                     + "; the usual selection only decides what of it the report says no listed model covers")


def marked(models: Iterable[str], full: Iterable[str]) -> list:
    """models, each of full followed by FULL_API_MARK: the form of
    test_models_list, test_models_api and the comment's record."""
    full = set(full)
    return [m + FULL_API_MARK if m in full else m for m in models]


def shown_tokens(tokens: Iterable[str]) -> str:
    """Models in the form of test_models_list (marked) as a message shows
    them: a marked one followed by " (full api)", as the line writes it."""
    return ", ".join(t[:-len(FULL_API_MARK)] + " (full api)" if t.endswith(FULL_API_MARK) else t for t in tokens)


def line_api_table(models: Iterable[str], full: Iterable[str], catalog: dict[str, dict]) -> list:
    """What the api suite runs on the models of a Test models line
    (npu_test plan.py line_api_caps, which each XRT test job applies among
    the models it runs, so a family whose first model a job cannot run
    keeps the whole contract on the next there): of models (models_npu, in
    the line's order), the chat models (model_suites) of each family but
    the draft models (a base_model, TWO_DRAFTER_FAMILIES' among them), the
    first of which and those in full (Decision.models_full_api: marked
    (full api), new or edited) run the whole contract; each later one the
    core cases ("core"), or one of NIGHTLY_API_MODELS only the response
    shape module ("shape"), with the changed modules either way.
    [{"family", "full", "core", "shape"}], for the families with a capped
    model, in the line's order."""
    full = set(full)
    rows: dict = {}
    for model in models:
        entry = catalog.get(model)
        if entry is None or runs_on_gpu(model, entry) or "api" not in model_suites(entry):
            continue
        name = family_of(entry)
        if not name or name in TWO_DRAFTER_FAMILIES or entry.get("base_model"):
            continue
        row = rows.get(name)
        if row is None:
            rows[name] = {"family": name, "full": [model], "core": [], "shape": []}
        elif model in full:
            row["full"].append(model)
        else:
            row["shape" if model in NIGHTLY_API_MODELS else "core"].append(model)
    return [row for row in rows.values() if row["core"] or row["shape"]]


# How the report, the changes job's log and its notice of each family with a
# capped model tell an author to keep a later model's whole api contract
# (#1739's review: a later model runs the core cases even when a changed
# kernel loads in it alone): the "(full api)" mark after it on the line
# (TEST_MODELS_FULL_API), shown on the run's own line (full_api_how).
FULL_API_HOW = ("To keep a later model's whole api contract (the one the change targets, or the only one a changed "
                "kernel loads in), write {mark} after it on the line, as in {line}.")


def full_api_example(tokens: Iterable[str], rows: Iterable[dict]) -> str:
    """The Test models line as its author writes it ("Test models: a, b
    (full api)"), tokens (in the form of test_models_list: in its order,
    each it marks followed by FULL_API_MARK) with the first model rows cap
    (line_api_table's core and shape, in the line's order) marked too, so
    that one runs its whole api contract; "" when rows cap none of tokens.
    Model ids alone, besides the key and the marks."""
    tokens = list(tokens)
    capped = {m for row in rows for m in (*row["core"], *row["shape"])}
    first = next((t for t in tokens if t in capped), None)
    if first is None:
        return ""
    return "Test models: " + shown_tokens(t + FULL_API_MARK if t == first else t for t in tokens)


def full_api_how(tokens: Iterable[str], rows: Iterable[dict], code: bool = False) -> str:
    """FULL_API_HOW on the run's own line (full_api_example of tokens and
    rows), the mark and the line in code spans for Markdown (code), or in
    quotes and plain for a log line and a notice; "" when rows cap none of
    tokens."""
    example = full_api_example(tokens, rows)
    if not example:
        return ""
    if code:
        return FULL_API_HOW.format(mark="`(full api)`", line=f"`{example}`")
    return FULL_API_HOW.format(mark='"(full api)"', line=example)


def rebuilt_engines(engines: Optional[DevkitEngines], family: str, built: Optional[set]) -> list:
    """The dev-kit engines a family runs (those serving it and, through
    engines.json "uses", what they build on) that the change rebuilds
    (built: devkit_build; None for every engine), for a report."""
    if engines is None:
        return []
    out, todo = set(), list(engines.serving({family}))
    while todo:
        engine = todo.pop()
        if engine not in out:
            out.add(engine)
            todo += engines.engines.get(engine, {}).get("uses") or []
    return sorted(e for e in out if built is None or e in built)


def first_path(text: Optional[str]) -> Optional[str]:
    """The repository path a reason starts with ("src/x.cpp belongs to ..."),
    for a report: None when it starts with none."""
    m = re.match(r"([\w.+-]+(?:/[\w.+-]+)+)", text or "")
    return m.group(1) if m and REPORT_NAME.fullmatch(m.group(1)) else None


def fixed_suite_models(suite: str, panel: str, asr_full: bool) -> tuple:
    """The models a suite besides chat runs of its own (SUITE_PR_MODELS) on
    either OS, on a pull request that is not families_only: with panel
    (changes panel), or the whole pr tier when it is ""."""
    if panel == "model":
        return PANEL_MODELS["model"] if suite in STAND_IN_SUITES else ()
    models = SUITE_PR_MODELS.get(suite, ())
    if suite == "asr" and panel and not asr_full:
        models = tuple(m for m in models if m not in PANEL_ASR_SPEECH)
    return models


def selected_suites(value: str) -> set:
    """The suites a suites output names ("all", "none" or a list)."""
    if value == "all":
        return set(SUITES)
    return {s for s in value.split(",") if s and s != "none"}


def listed_suites(model: str, entry: dict) -> set:
    """The suites the NPU test jobs run a listed model in, when the change
    selects them: every suite of its kind (model_suites), and serving too
    for a model of its own list."""
    return model_suites(entry) | ({"serving"} if model in SUITE_PR_MODELS["serving"] else set())


def drafter_kind(entry: dict) -> str:
    """The drafter a model of a TWO_DRAFTER_FAMILIES family is: "mtp" for a
    draft package with MTP_DRAFT_FILE, else "dflash"."""
    files = entry.get("files")
    return "mtp" if isinstance(files, list) and MTP_DRAFT_FILE in files else "dflash"


def family_cover(name: str, catalog: dict[str, dict], runs: set, tested: set) -> list:
    """The model a runner runs (runs) that would cover family name when no
    tested model is of it, its smallest (download_size); for a family of two
    kinds of drafter (TWO_DRAFTER_FAMILIES), the smallest of each kind no
    tested model is. [] when the tested models cover it."""
    models = sorted((m for m, e in catalog.items() if m in runs and family_of(e) == name),
                    key=lambda m: (download_size(catalog, m), m))
    if name not in TWO_DRAFTER_FAMILIES:
        return models[:1] if not tested & set(models) else []
    kinds: dict = {}
    for model in models:
        kinds.setdefault(drafter_kind(catalog[model]), []).append(model)
    return sorted((ms[0] for ms in kinds.values() if not tested & set(ms)),
                  key=lambda m: (download_size(catalog, m), m))


def suite_items(suites: Iterable[str], panel: str, asr_full: bool, tested: set, runs: set,
                why: Iterable[str] = ()) -> list:
    """The items of the models a pull request's selected suites (suites) run
    of their own, when it is not families_only: the panel's (panel, every
    one of them) when chat runs, and each other suite's own
    (fixed_suite_models) no tested model is, less the panel's already named;
    of the models a runner runs (runs), as npu_test plan.py keeps only the
    catalog's. why: what reached beyond the families (the panel item's
    via)."""
    suites = set(suites)
    items, named = [], []
    if panel and "chat" in suites:
        named = [m for m in PANEL_MODELS[panel] if m in runs and m not in tested]
        if named:
            items.append({"kind": "panel", "subject": panel, "via": list(why), "cover": named})
    for suite in SUITES:
        if suite != "chat" and suite in suites:
            missing = [m for m in fixed_suite_models(suite, panel, asr_full)
                       if m in runs and m not in tested and m not in named]
            if missing:
                items.append({"kind": "suite", "subject": suite, "via": [panel] if panel else [], "cover": missing})
    return items


def models_line_report(d: Decision, catalog: dict[str, dict], engines: Optional[DevkitEngines]) -> dict:
    """The report of a run with a Test models line: the line's models
    (list), those it marks "(full api)" (full_api), those added for their
    new weights (added), what each test job tests with it (jobs: the NPU
    test jobs, Test Windows HIPEP, the models-from-source jobs, the
    benches) and whether it runs (runs), what api runs on the models of a
    family with several (api_line: line_api_table), and the items: what
    the change reaches that the usual selection tests and no model the
    jobs test covers, each with the smallest model a runner runs that
    would (cover, by download_size), or the models a panel, a suite of its
    own, the HIPEP smoke test or the models-from-source jobs would run.

    A listed model is tested when it loads: an NPU one in a suite of its
    kind the change selects (listed_suites; any while the dev kit may stage
    more, which devkit_stage.py --test-models then reports), an oga-hipep
    one when Test Windows HIPEP runs. A family counts as covered by any of
    its tested models (one of each kind of drafter for TWO_DRAFTER_FAMILIES),
    but a catalog entry the change edits only by itself (entry); a kernel
    output by any that loads it, as kernel_models takes outputs and their
    loaders (kernel_outputs: each design of an artifact of several is an
    output, slot_outputs; a verify kernel is its draft package's alone,
    kernel_loads); a panel, a suite's own models and the HIPEP smoke model
    only by themselves, a family the smoke test adds a model of by any of
    its own. A family a kernel's item names a model of is that item's
    (npu_test plan.py: the kernel pick stands for its family). With every
    dev-kit engine rebuilt (devkit_everything) no engine's family is an
    item: the jobs run the panel (devkit_stage.py: no model per engine), or
    the whole tier, whose engines devkit_stage.py reports. Listed models no
    job loads are items too (untested). JSON, for render_models_report (the
    changes job's summary) and the pull request's comment
    (test-models-comment.yml)."""
    runs = set(split_downloads(catalog, catalog)[0])
    suites = selected_suites(d.suites_value())
    product = d.run_tests and bool(suites)
    if d.devkit_stage():
        loaded = d.models_npu()
    elif product:
        loaded = [m for m in d.models_npu() if m in catalog and listed_suites(m, catalog[m]) & suites]
    else:
        loaded = []
    tested = set(loaded) | (set(d.models_hipep()) if d.runs_hipep() else set())

    def size(model: str) -> tuple:
        return download_size(catalog, model), model

    items: list = []

    def add(kind: str, subject: str, cover: Iterable[str], via: Iterable[str] = ()) -> None:
        items.append({"kind": kind, "subject": subject, "via": list(via), "cover": list(cover)})

    def family(kind: str, name: str, via: Iterable[str] = ()) -> None:
        cover = family_cover(name, catalog, runs, tested)
        if cover:
            add(kind, name, cover, via)

    if product:
        for name in sorted(d.full_families()):
            family("family", name)
        for model in sorted(d.edited_models):
            if model in runs and model not in tested and model not in d.new_models:
                add("entry", model, [model])
        kernels: list = []
        if d.kernel_outputs is None:
            reached: dict = {}
            for model, name in d.kernel_models.items():
                if name not in d.families and model in runs:
                    reached.setdefault(name, []).append(model)
            for name, models in sorted(reached.items()):
                if not tested & set(models):
                    kernels.append({"kind": "kernel-family", "subject": name, "via": [],
                                    "cover": [min(models, key=size)]})
        else:
            for output, loaders in sorted(d.kernel_outputs.items()):
                models = sorted((m for m in loaders if m in runs), key=size)
                if models and not tested & set(models):
                    kernels.append({"kind": "kernel", "subject": output, "via": models, "cover": models[:1]})
        named = {family_of(catalog[m]) for item in kernels for m in item["cover"] if m in catalog}
        for name in sorted(d.one_model_families() - named):
            family("one-model", name)
        items += kernels
        why = first_path(d.unconfined)
        if not d.families_only():
            # Chat runs when the dev kit stages too (devkit_stage.py), which
            # reports the suites it adds.
            items += suite_items(suites | ({"chat"} if d.devkit_stage() else set()), d.panel(), d.asr_full,
                                 tested, runs, [why] if why else [])
            if not d.panel():
                where = first_path(d.tier_block) or why
                add("tier", "pr", [], [where] if where else [])
    if not d.devkit_everything:
        for name in sorted(d.devkit_families):
            family("engine", name, rebuilt_engines(engines, name, d.devkit_build))
    if d.runs_hipep():
        hipep = set(d.models_hipep())
        if d.hipep_full:
            add("hipep-panel", "oga-hipep", [])
        else:
            missing = []
            for model in (m for m in d.hipep_smoke().split(",") if m):
                name = family_of(catalog.get(model) or {})
                if model in hipep or (model != HIPEP_SMOKE_MODEL and name and any(
                        family_of(catalog.get(m) or {}) == name for m in hipep)):
                    continue
                missing.append(model)
            if missing:
                add("hipep", "oga-hipep", missing)
    if d.run_tests and d.source_build:
        if not d.models_source():
            add("source", "models-from-source", SOURCE_TEST_MODELS)
        add("extension", EXTENSION_TEST_MODEL, [])
    for model in d.test_models or ():
        if model in d.test_gpu:
            if not d.runs_hipep():
                add("untested", model, [], ["hipep"])
        elif model not in tested and not d.devkit_stage():
            add("untested", model, [], ["kind" if product else "npu"])
    # The api suite's cap on a family's later models (line_api_table), when
    # the XRT jobs may run api: the change selects it, or the dev kit
    # stages and devkit_stage.py may add it; none with the cap off.
    api = ((product and "api" in suites) or d.devkit_stage()) and d.api_line_cap
    # A verified dev-kit swap (skip_for_swap) builds and tests nothing: its
    # verdict is the run's that tested the commit the swap was made on, and
    # so is the list the comment records for it (carried).
    return {"version": 1, "source": "changes", "list": list(d.test_models or ()), "added": d.models_added(),
            "full_api": list(d.test_full_api),
            "jobs": {"npu": d.models_npu(), "hipep": d.models_hipep(), "source": d.models_source(),
                     "bench": d.models_bench()},
            "runs": {"npu": bool(product or d.devkit_stage()), "hipep": d.runs_hipep(),
                     "source": bool(d.run_tests and d.source_build), "bench": d.bench()},
            "bench_picks": list(d.bench_models() or ()) if d.bench() else [],
            "carried": d.swap_verified,
            "api_line": line_api_table(d.models_npu(), d.models_full_api(), catalog)
            if api and not d.swap_verified else [],
            "items": [] if d.swap_verified else items}


def models_line_error_report(exc: ModelsLineError) -> dict:
    """The report of a run whose Test models line CI cannot use: what is
    wrong (TEST_MODELS_ERRORS) and the catalog models closest to its unknown
    tags, never the tags themselves (anyone's text)."""
    return {"version": 1, "source": "changes", "error": {"kind": exc.kind, "suggestions": exc.suggestions[:10]}}


def write_models_report(path: Path, report: dict) -> None:
    """Writes a report where Build and Test uploads it from (the comment's
    artifact), making its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def _ids(value, limit: int, pattern: re.Pattern = MODEL_ID) -> list:
    if not isinstance(value, list) or len(value) > limit or not all(
            isinstance(v, str) and pattern.fullmatch(v) for v in value):
        raise ValueError(f"not a list of at most {limit} names: {str(value)[:80]!r}")
    return list(value)


def check_models_report(data, source: str) -> dict:
    """A report as models_line_report (source "changes") or devkit_stage.py
    (source "devkit-stage") writes it, checked field by field: the comment
    renders a pull request run's artifact, anyone's, and takes nothing from
    it but model ids, names (MODEL_ID, REPORT_NAME), item kinds and job
    names it knows, and true or false. ValueError for anything else."""
    if not isinstance(data, dict) or data.get("version") != 1 or data.get("source") != source:
        raise ValueError(f"not a version 1 {source} report")
    if "error" in data:
        error = data["error"]
        if (set(data) != {"version", "source", "error"} or not isinstance(error, dict)
                or set(error) != {"kind", "suggestions"} or error["kind"] not in TEST_MODELS_ERRORS):
            raise ValueError("a malformed error")
        return {"error": {"kind": error["kind"], "suggestions": _ids(error["suggestions"], 10)}}
    out: dict = {}
    if source == "changes":
        out["list"] = _ids(data.get("list"), 100)
        out["added"] = _ids(data.get("added"), 100)
        out["bench_picks"] = _ids(data.get("bench_picks"), 100)
        jobs, runs = data.get("jobs"), data.get("runs")
        if not (isinstance(jobs, dict) and set(jobs) == set(TEST_MODELS_JOBS)
                and isinstance(runs, dict) and set(runs) == set(TEST_MODELS_JOBS)
                and all(isinstance(v, bool) for v in runs.values())):
            raise ValueError("malformed jobs or runs")
        out["jobs"] = {k: _ids(jobs[k], 200) for k in TEST_MODELS_JOBS}
        out["runs"] = dict(runs)
        carried = data.get("carried", False)
        if not isinstance(carried, bool):
            raise ValueError("carried is not true or false")
        out["carried"] = carried
        # Neither in the report of a branch from before the api cap.
        out["full_api"] = _ids(data.get("full_api", []), 100)
        api_line = data.get("api_line", [])
        if not isinstance(api_line, list) or len(api_line) > 100:
            raise ValueError("api_line is no list of at most 100 families")
        out["api_line"] = []
        for row in api_line:
            if (not isinstance(row, dict) or set(row) != {"family", "full", "core", "shape"}
                    or not isinstance(row["family"], str) or not REPORT_NAME.fullmatch(row["family"])):
                raise ValueError(f"a malformed api_line row: {str(row)[:80]!r}")
            out["api_line"].append({"family": row["family"],
                                    **{key: _ids(row[key], 100) for key in ("full", "core", "shape")}})
    items = data.get("items")
    if not isinstance(items, list) or len(items) > 500:
        raise ValueError("no list of at most 500 items")
    out["items"] = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"kind", "subject", "via", "cover"} \
                or item["kind"] not in TEST_MODELS_KINDS or not isinstance(item["subject"], str) \
                or not REPORT_NAME.fullmatch(item["subject"]):
            raise ValueError(f"a malformed item: {str(item)[:80]!r}")
        if item["kind"] == "untested" and not (len(item["via"]) == 1 and item["via"][0] in TEST_MODELS_UNTESTED):
            raise ValueError("an untested item without a known reason")
        out["items"].append({"kind": item["kind"], "subject": item["subject"],
                             "via": _ids(item["via"], 100, REPORT_NAME), "cover": _ids(item["cover"], 20)})
    return out


def _code(names: Iterable[str], limit: int = 0) -> str:
    names = list(names)
    shown = names[:limit] if limit else names
    more = f" and {len(names) - len(shown)} more" if len(shown) < len(names) else ""
    return ", ".join(f"`{n}`" for n in shown) + more


def _code_tokens(tokens: Iterable[str]) -> str:
    """Models in the form of test_models_list (marked: a record's, checked
    by TEST_MODELS_RECORD, or a report's) in code spans, each marked one
    followed by "(full api)"."""
    return ", ".join(f"`{t[:-len(FULL_API_MARK)]}` (full api)" if t.endswith(FULL_API_MARK) else f"`{t}`"
                     for t in tokens)


def report_tokens(report: dict) -> list:
    """A changes report's list in the form of test_models_list: in its
    order, each model it marks (full api) followed by FULL_API_MARK."""
    return marked(report.get("list", []), report.get("full_api", ()))


def item_text(item: dict) -> str:
    """Why the usual selection tests an item (TEST_MODELS_KINDS, with its
    via). Text of this file's, and the item's names in code spans."""
    why = TEST_MODELS_KINDS[item["kind"]][1]
    via = item["via"]
    if item["kind"] == "untested":
        return TEST_MODELS_UNTESTED[via[0]]
    if item["kind"] in ("kernel", "staged-kernel"):
        return why.format(via=f" (loaded by {_code(via, 6)})" if via else "")
    if item["kind"] == "engine":
        return why.format(via=f" ({_code(via, 6)})" if via else "")
    if item["kind"] in ("panel", "tier"):
        return why.format(via=f" (e.g. {_code(via[:1])})" if via else "")
    if item["kind"] == "suite":
        return why.format(via=f" beside the {_code(via[:1])} panel" if via else " (the whole pr tier)")
    return why


def item_row(what: str, subject: str, texts: Iterable[str], cover: Iterable[str]) -> str:
    """A report's table row: what, why the usual selection tests it (for a
    listed model no job loads, why), and the models that would cover it."""
    empty = ("none: take it off the line" if what == TEST_MODELS_KINDS["untested"][0]
             else "none: delete the line for the usual selection")
    return f"| {what} `{subject}` | {'; '.join(texts)} | {_code(cover, 6) or empty} |"


def render_item(item: dict) -> str:
    """One item of a report as a table row (item_row)."""
    return item_row(TEST_MODELS_KINDS[item["kind"]][0], item["subject"], [item_text(item)], item["cover"])


def render_models_report(report: Optional[dict], staged: Optional[dict] = None) -> str:
    """The Markdown of a run's Test models reports, checked as
    check_models_report checks them: the changes job's (report: what
    each job tests, and what of the usual selection no listed model
    covers) and devkit-stage's (staged: the staged kernels no listed model
    loads). The changes job's summary, devkit-stage's and the comment's."""
    out: list = []
    if report is not None and "error" in report:
        error = report["error"]
        close = f" Close matches: {_code(error['suggestions'])}." if error["suggestions"] else ""
        return (f"The description's **Test models** line cannot be used: {TEST_MODELS_ERRORS[error['kind']]} "
                f"(the changes job's log names it).{close} Fix or delete the line, then re-run the checks.\n")
    if report is not None and report.get("carried"):
        return ("The head is a verified dev-kit swap commit, or carries the verdict of one: this run builds and "
                f"tests nothing, so the line ({_code(report['list'])}) picks nothing here. The pull request's Test "
                "models comment records the list of the run whose verdict it carries, which the merge queue "
                "checks its own against.\n")
    items = (report or {}).get("items", []) + (staged or {}).get("items", [])
    # A listed model no job loads (untested) is in no job's row.
    untested = {item["subject"] for item in items if item["kind"] == "untested"}
    if report is not None:
        def job(key: str, what: str) -> str:
            models = [m for m in report["jobs"][key] if m not in untested]
            if not report["runs"][key]:
                state = "does not run for this change" + (f" ({_code(models)} listed)" if models else "")
            else:
                state = _code(models) if models else "no listed model: it tests nothing"
            return f"| {what} | {state} |"

        out += ["| | Models |", "|---|---|",
                f"| Listed | {_code_tokens(report_tokens(report))} |",
                f"| Added for their new weights | {_code(report['added']) or 'none'} |",
                job("npu", "NPU test jobs (Linux, Windows; XRT, HRX)"),
                job("hipep", "Test Windows HIPEP")]
        if report["runs"]["source"]:
            out += [job("source", "Models-from-source jobs"),
                    f"| Model-extension jobs | nothing: their model, `{EXTENSION_TEST_MODEL}`, is the extension's "
                    "own |"]
        if report["runs"]["bench"]:
            picks = report["bench_picks"]
            out.append(f"| Dev-kit benches (when on) | {_code(report['jobs']['bench']) or 'none'}"
                       + (f" of the picks {_code(picks)}" if picks else "") + " |")
        out.append("")
        if report.get("api_line") and report["runs"]["npu"]:
            # line_api_table: what api runs on each family's models, and
            # how to keep a capped one's whole contract, on this line.
            how = full_api_how(report_tokens(report), report["api_line"], code=True)
            out += ["**api on a family's later models.** The XRT test jobs run the whole api contract on the first "
                    "model of each family on the line that the job runs, on a model the line marks `(full api)`, on "
                    "one the change adds or whose catalog entry it edits, and on every draft model; on the family's "
                    "later models, the core cases, those sensitive to the job and the modules the change edits (on "
                    "one of the nightly's api list, whose every case runs within a day, `test_response_shape` and "
                    "the edited modules). Family by family:", "",
                    "| Family | Whole contract | Core cases | Response shape |", "|---|---|---|---|",
                    *(f"| `{row['family']}` | {_code(row['full'])} | {_code(row['core']) or 'none'} | "
                      f"{_code(row['shape']) or 'none'} |" for row in report["api_line"][:100]), ""]
            if how:
                out += [how, ""]
    # One row per what and subject, both reports' items merged: one reason
    # per kind (the vias of its items together), and the models that would
    # cover them.
    merged: dict = {}
    for item in items:
        kinds = merged.setdefault((TEST_MODELS_KINDS[item["kind"]][0], item["subject"]), {})
        via, cover = kinds.setdefault(item["kind"], ([], []))
        via += [v for v in item["via"] if v not in via]
        cover += [m for m in item["cover"] if m not in cover]
    rows = []
    for (what, subject), kinds in merged.items():
        texts = [item_text({"kind": kind, "subject": subject, "via": via, "cover": cover})
                 for kind, (via, cover) in kinds.items()]
        cover = list(dict.fromkeys(m for _, models in kinds.values() for m in models))
        rows.append(item_row(what, subject, texts, cover))
    if rows:
        out += ["**Not covered by the list.** What the change reaches that the usual selection tests and no "
                "model of the list does (add a model on the right to the line to cover it, or delete the line "
                "for the usual selection):", "",
                "| What | Why the usual selection tests it | Covered by |", "|---|---|---|", *rows[:200]]
        if len(rows) > 200:
            out.append(f"| ... | {len(rows) - 200} more | |")
    elif report is not None or staged is not None:
        out.append("Every reach of the change that the usual selection tests is covered by a model of the list.")
    return "\n".join(out) + "\n"


def comment_record(text: Optional[str]) -> Optional[dict]:
    """The record (TEST_MODELS_RECORD) a Test models comment's text holds:
    {head, run, attempt, models}; None when it holds none."""
    m = TEST_MODELS_RECORD.search(text or "")
    if not m:
        return None
    return {"head": m.group(1), "run": m.group(2), "attempt": m.group(3),
            "models": [x for x in m.group(4).split(",") if x]}


def models_line_comment(changes_report: Optional[dict], devkit_report: Optional[dict], run_id: str,
                        head_sha: str, repository: str, run_attempt: str = "1",
                        previous: Optional[str] = None) -> str:
    """The pull request's Test models comment for one Build and Test run of
    it (test-models-comment.yml): TEST_MODELS_MARKER, the record of the list
    the run tested (TEST_MODELS_RECORD; none without a line, or when the
    line could not be used; for a verified dev-kit swap's run, carried, the
    one previous, the text of the comment it replaces, records), and
    render_models_report's text. The record holds the list as
    test_models_list does: in its order, each model it marks (full api)
    followed by FULL_API_MARK (report_tokens). The reports must be
    check_models_report's; run_id, run_attempt and head_sha come from the
    workflow_run event."""
    run = re.sub(r"\D", "", run_id)
    attempt = re.sub(r"\D", "", run_attempt) or "1"
    head = re.sub(r"[^0-9a-f]", "", head_sha.lower())
    if not run or not SHA.match(head):
        raise ValueError("no run id or head commit")
    listed = report_tokens(changes_report) if changes_report else []
    carried = bool(changes_report and changes_report.get("carried"))
    if carried:
        listed = (comment_record(previous) or {}).get("models", [])
    url = f"https://github.com/{repository}/actions/runs/{run}"
    lines = [TEST_MODELS_MARKER,
             f"<!-- flm-test-models-record head={head} run={run} attempt={attempt} models={','.join(listed)} -->",
             "### Test models", ""]
    name = f"[Build and Test run {run}]({url})" + (f" (attempt {attempt})" if attempt != "1" else "")
    if changes_report is None:
        lines += [f"{name} for `{head[:10]}` tested no Test models list: the description has no **Test models** "
                  "line, or the run did not get as far as reading it."]
        return "\n".join(lines) + "\n"
    if "error" in changes_report:
        lines += [f"{name} for `{head[:10]}`:", "", render_models_report(changes_report)]
        return "\n".join(lines)
    if carried:
        tested = f"tested {_code_tokens(listed)}" if listed else "tested no Test models list"
        lines += [f"{name} for `{head[:10]}` built and tested nothing: its head is a verified dev-kit swap "
                  "commit, or carries the verdict of one, which is the verdict of the run that tested the commit "
                  f"the swap was made on. So this records the list of the run recorded here before it: that run "
                  f"{tested}."]
        now = report_tokens(changes_report)
        if now != listed:
            lines += ["", f"The description now names {_code_tokens(now)}, which no run of this pull request "
                          "tested on these binaries (in this order, with these marks): the merge queue fails an "
                          "entry with that list. Set the line back, or push a commit whose run tests the new list."]
        return "\n".join(lines) + "\n"
    lines += [f"{name} for `{head[:10]}` tested the models the description's **Test models** line names, and "
              "those the change gives new weights, in the suites the change reaches, instead of the usual "
              "selection:", "", render_models_report(changes_report, devkit_report),
              "The merge queue tests the list the description names then, and fails when it differs from the one "
              "this run tested, in its order or its (full api) marks too: after editing the line, re-run this pull "
              "request's checks (Re-run all jobs, or a push) before queueing it."]
    return "\n".join(lines) + "\n"


def read_models_report(path: Path, source: str, limit: int = 60000) -> Optional[dict]:
    """A report file the comment workflow downloaded, checked
    (check_models_report); None when there is none."""
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if len(raw) > limit:
        raise ValueError(f"{path.name}: over {limit} bytes")
    return check_models_report(json.loads(raw.decode("utf-8")), source)


def models_line_record(api, number: int) -> Optional[dict]:
    """The record (comment_record) of pull request number's Test models
    comment, the one TEST_MODELS_BOT updated last: {head, run, attempt,
    models}; None when it has none."""
    newest = None
    for page in range(1, 51):
        items = api.get(f"issues/{number}/comments", {"per_page": 100, "page": page})
        items = items if isinstance(items, list) else []
        for c in items:
            if (isinstance(c, dict) and _record(c.get("user")).get("login") == TEST_MODELS_BOT
                    and str(c.get("body") or "").startswith(TEST_MODELS_MARKER)
                    and (newest is None or str(c.get("updated_at")) >= str(newest.get("updated_at")))):
                newest = c
        if len(items) < 100:
            break
    return comment_record(str(newest.get("body"))) if newest else None


def pr_last_run(api, head: str) -> tuple[Optional[dict], str]:
    """({id, attempt}, "") of the pull request run of Build and Test whose
    Test models record a merge queue entry checks: the newest completed
    pull_request run on head that succeeded or failed (the runs
    test-models-comment.yml comments for), and its latest attempt. As
    pr_npu_run does, it passes over newer runs still at their first
    attempt (the one marking a draft ready starts), but not a run being
    re-run, whose record is still to come. (None, why) otherwise; GitHubError
    for an API failure."""
    listed = _record(api.get(f"actions/workflows/{Path(BUILD_AND_TEST).name}/runs",
                             {"event": "pull_request", "head_sha": head, "per_page": 100})).get("workflow_runs")
    runs = [r for r in listed if isinstance(r, dict) and r.get("event") == "pull_request"
            and r.get("head_sha") == head and str(r.get("id")).isdigit()] if isinstance(listed, list) else []
    runs.sort(key=lambda r: (str(r.get("created_at")), int(r["id"])), reverse=True)
    for r in runs:
        attempt = str(r.get("run_attempt") or 1)
        if r.get("status") != "completed":
            if attempt != "1":
                return None, f"run {r['id']} on {head[:10]} is being re-run (attempt {attempt})"
            continue
        if r.get("conclusion") in ("success", "failure"):
            return {"id": str(r["id"]), "attempt": attempt}, ""
    return None, f"no pull_request run of Build and Test on {head[:10]} has passed or failed"


def models_line_guard(api, queue_ref: str, models: list, wait: float = TEST_MODELS_WAIT,
                      pause: float = TEST_MODELS_PAUSE, sleep=time.sleep, clock=time.monotonic) -> Optional[str]:
    """Why a merge queue entry whose Test models line names models (in the
    form of test_models_list: in its order, each it marks (full api)
    followed by FULL_API_MARK) cannot test them, or None when it can: the
    pull request its queue ref names (QUEUE_REF; its head from the API, as
    the ref holds the entry's base) must have a Test models comment whose
    record (models_line_record) is of its last run on that head
    (pr_last_run: that run, and the attempt of it that completed last) and
    holds the same models in the same order with the same marks, which
    pick the model of each family whose whole api contract runs
    (line_api_table). The comment is updated when that run completes, so
    an entry queued at once waits up to wait seconds for it, looking every
    pause seconds; an older record (an earlier run's, or the same run's
    before a re-run) is not that run's list."""
    lead = "the test list changed after the last PR run; re-run the PR"
    m = QUEUE_REF.match(queue_ref or "")
    if not m:
        return f"{lead} (the merge queue ref {queue_ref or '(none)'} names no pull request)"
    number = int(m.group(1))
    deadline = clock() + wait
    head, last, record, error = "", None, None, ""
    while True:
        try:
            head = head or str(_record(_record(api.get(f"pulls/{number}")).get("head")).get("sha") or "")
            last, error = pr_last_run(api, head) if SHA.match(head) else (None, "")
            record = models_line_record(api, number)
        except GitHubError as exc:
            last, record, error = None, None, str(exc)
        if last and record and (record["head"], record["run"], record["attempt"]) == (head, last["id"],
                                                                                      last["attempt"]):
            break
        if clock() >= deadline:
            break
        sleep(pause)
    if not SHA.match(head):
        return f"{lead}: pull request #{number}'s head cannot be read ({error or 'no head commit'})"
    if last is None:
        return (f"{lead}: pull request #{number} has no run on its head {head[:10]} whose Test models record "
                f"counts ({error or 'none'}); re-run its checks, then queue it again")
    if record is None:
        return (f"{lead}: pull request #{number} has no Test models comment recording the list a run of it "
                f"tested; re-run its checks so that one does (or the Test models comment run of run {last['id']}, "
                "if that failed), then queue it again")
    if (record["head"], record["run"], record["attempt"]) != (head, last["id"], last["attempt"]):
        return (f"{lead}: pull request #{number}'s Test models comment records run {record['run']} (attempt "
                f"{record['attempt']}) on {record['head'][:10]}, not its last run on its head {head[:10]}, run "
                f"{last['id']} (attempt {last['attempt']}); re-run the Test models comment run of that run if it "
                "failed, or re-run its checks, then queue it again")
    if record["models"] != list(models):
        return (f"{lead}: run {record['run']} of pull request #{number} tested "
                + (shown_tokens(record["models"]) if record["models"] else "with no Test models line")
                + f", and its description now names {shown_tokens(models)} (the order and the (full api) marks "
                "count: they pick the models that run the whole api contract); re-run its checks with the line as "
                "it is now, then queue it again")
    return None


def models_line_comment_main(args) -> int:
    """--test-models-comment: prints {"body": ...}, the comment for the
    reports in args.test_models_comment (changes/report.json and
    devkit/report.json), to stdout, with the text of the comment it
    replaces (--previous-comment, for a verified swap's run); 1 for a report
    that is not as this file and devkit_stage.py write them."""
    root = args.test_models_comment
    try:
        changes_report = read_models_report(root / "changes" / "report.json", "changes")
        devkit_report = read_models_report(root / "devkit" / "report.json", "devkit-stage") if changes_report else None
        previous = None
        if args.previous_comment is not None and args.previous_comment.is_file():
            previous = args.previous_comment.read_text(encoding="utf-8", errors="replace")
        body = models_line_comment(changes_report, devkit_report, args.run_id, args.head_sha, args.repository,
                                   args.run_attempt, previous)
    except (OSError, ValueError) as exc:
        print(f"::error title=Test models::the Test models report cannot be used: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"body": body}))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="", help="Base commit; empty or all-zero means unknown.")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--files", nargs="*",
                        help="Changed files, instead of diffing base...head. With --base the "
                             "catalog diffs and changed lines still come from git.")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--github-output", action="store_true",
                        help="Also append the outputs to $GITHUB_OUTPUT, and the change to the engine and "
                             "frontend tables (family_table_changes) to $GITHUB_STEP_SUMMARY when that is set.")
    parser.add_argument("--event", default="",
                        help="The GitHub event; merge_group selects as pull_request does (Decision.pr_selection), "
                             "and only pull_request may reuse main's packages (build).")
    parser.add_argument("--swap-verified", default="", choices=("", "true", "false"),
                        help="\"true\": the head is a verified dev-kit swap commit (devkit_swap.py verify), "
                             "so nothing is built or tested again")
    parser.add_argument("--swap-carried", default="",
                        help="with --swap-verified true: the head is no swap commit but carries the verdict "
                             "of this one (devkit_swap.py verify --carry)")
    parser.add_argument("--build-judge", action="store_true",
                        help="This copy is main's, judging a pull request's build (Build and Test's \"Judge the "
                             "build from main's copy\"): the code that decides the reuse (DECIDERS) is no build "
                             "input, nor the CI no build runs (one only a comment names), and build-and-test.yml "
                             "one only when a job that builds a package changed.")
    parser.add_argument("--npu-judge", action="store_true",
                        help="This copy is main's, judging whether a pull request runs its NPU test jobs (Build "
                             "and Test's \"Judge the NPU tests from main's copy\"): prints npu (add_npu), with "
                             "the build inputs judged as --build-judge judges them.")
    parser.add_argument("--queue-judge", action="store_true",
                        help="This copy is main's, judging whether a merge queue entry (--event merge_group) runs "
                             "its NPU test jobs (the same step, on merge_group): prints npu (add_npu), as "
                             "--npu-judge does, where NPU test code its pull request's own run tested on the NPU "
                             "(NPU_TEST_FILES; pr_npu_run, through --queue-ref) needs no run either.")
    parser.add_argument("--queue-ref", default="",
                        help="With --queue-judge: the entry's merge_group.head_ref, which names its pull request. "
                             "The pull request's runs are read from the GitHub API (pr_npu_run: $GITHUB_API_URL, "
                             "--repository, $GH_TOKEN). Without it no run is known, and NPU test code runs.")
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY") or "ROCm/FastFlowLM",
                        help="owner/name of this repository, for --queue-ref (default $GITHUB_REPOSITORY)")
    parser.add_argument("--pr-body-file", type=Path, default=None,
                        help="The pull request's description as the GitHub API gives it when the run starts (Build "
                             "and Test's changes job writes it to a file): with --event pull_request or "
                             "merge_group, its Test models line, if any, names the models every test job tests "
                             "(apply_models_line, the test_models outputs).")
    parser.add_argument("--test-models-report", type=Path, default=None,
                        help="With a Test models line: write its report (models_line_report: the models each job "
                             "tests, and what of the usual selection no listed model covers) to this file, as "
                             "JSON, for the pull request's Test models comment (test-models-comment.yml).")
    parser.add_argument("--api-line-cap", choices=("on", "off"), default="on",
                        help="With a Test models line, whether the XRT jobs' api suite runs only a part of its "
                             "contract on a family's later models (on, the default; test_models_api, "
                             "line_api_table), or the whole contract on every model, as before the cap (off: "
                             "test_models_api is empty and the report shows no cap). The repository variable "
                             "CI_API_LINE_CAP, through detect-changes.")
    parser.add_argument("--test-models-guard", default=None, metavar="MODELS",
                        help="Only check, for a merge queue entry (--queue-ref) whose Test models line names "
                             "MODELS (comma-separated, in its order, marked: test_models_list), that its pull "
                             "request's run on its head tested the same list, as that pull request's Test models "
                             "comment records it (models_line_guard): exit 1 when it did not.")
    parser.add_argument("--test-models-comment", type=Path, default=None, metavar="DIR",
                        help="Only print the Test models comment, {\"body\": ...} as JSON, for the reports a "
                             "Build and Test run uploaded (DIR/changes/report.json, DIR/devkit/report.json), with "
                             "--run-id and --head-sha (test-models-comment.yml); exit 1 for a report this file "
                             "did not write as it is.")
    parser.add_argument("--run-id", default="", help="With --test-models-comment: the Build and Test run.")
    parser.add_argument("--head-sha", default="", help="With --test-models-comment: the commit that run tested.")
    parser.add_argument("--run-attempt", default="1",
                        help="With --test-models-comment: the attempt of that run that completed.")
    parser.add_argument("--previous-comment", type=Path, default=None,
                        help="With --test-models-comment: a file holding the text of the comment the new one "
                             "replaces, whose record a verified dev-kit swap's run carries.")
    args = parser.parse_args(argv)
    if args.test_models_comment is not None:
        return models_line_comment_main(args)
    if args.test_models_guard is not None:
        if not args.queue_ref:
            parser.error("--test-models-guard needs --queue-ref")
        api = GitHub(args.repository, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "",
                     os.environ.get("GITHUB_API_URL") or "https://api.github.com")
        models = [m for m in args.test_models_guard.split(",") if m]
        why = models_line_guard(api, args.queue_ref, models)
        if why:
            print(f"::error title=Test models::{why}")
            return 1
        print(f"Test models: the pull request's run on its head tested the same list ({shown_tokens(models)})")
        return 0
    if args.swap_carried and not SHA.match(args.swap_carried):
        parser.error(f"--swap-carried {args.swap_carried!r} is no commit id")
    if args.npu_judge and args.queue_judge:
        parser.error("--npu-judge judges a pull request and --queue-judge its merge queue entry: give one")
    if args.queue_ref and not args.queue_judge:
        parser.error("--queue-ref is for --queue-judge or --test-models-guard")

    known_base = bool(args.base.strip("0 "))
    git = Git(args.repo, args.base, args.head) if known_base else None
    if args.files is not None:
        files: Optional[list[str]] = [f.replace("\\", "/") for f in args.files]
    else:
        files = git.files() if git else None
    head_catalog = git.show("head", MODEL_LIST) if git else None
    if head_catalog is None:
        try:
            head_catalog = (args.repo / MODEL_LIST).read_text(encoding="utf-8")
        except OSError:
            head_catalog = None

    engines_text = git.show("head", DEVKIT_ENGINES) if git else None
    if engines_text is None:
        try:
            engines_text = (args.repo / DEVKIT_ENGINES).read_text(encoding="utf-8")
        except OSError:
            engines_text = None
    devkit_engines = DevkitEngines.parse(engines_text)
    try:
        decision = decide(files, git, head_catalog, devkit_engines,
                          engine_library_files(devkit_engines, args.repo), args.repo,
                          pull_request=args.event in ("pull_request", "merge_group"),
                          judged=args.build_judge or args.npu_judge or args.queue_judge)
    except ConfigError as exc:
        print(f"::error::{exc}")
        return 1
    decision.pull_request = args.event == "pull_request"
    decision.merge_group = args.event == "merge_group"
    decision.push = args.event == "push"
    decision.api_line_cap = args.api_line_cap == "on"
    if args.swap_verified == "true":
        decision.skip_for_swap(args.swap_carried)
    elif git and decision.devkit_stage():
        after_swap(decision, git, head_catalog, devkit_engines, args.repo)
    if args.npu_judge or args.queue_judge:
        npu_run = None
        if args.queue_ref:
            api = GitHub(args.repository, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "",
                         os.environ.get("GITHUB_API_URL") or "https://api.github.com")
            npu_run = lambda: pr_npu_run(api, args.queue_ref)  # noqa: E731
        add_npu(decision, files, git, args.repo, queue=args.queue_judge, npu_run=npu_run)
    body = None
    if args.pr_body_file is not None:
        try:
            body = args.pr_body_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"::warning title=Test models::cannot read the description ({exc.strerror}): no Test models "
                  "line is read, so the usual selection runs")
    summary = os.environ.get("GITHUB_STEP_SUMMARY") if args.github_output else None
    try:
        apply_models_line(decision, body, head_catalog)
    except ModelsLineError as exc:
        print(f"::error title=Test models::{exc}")
        report = models_line_error_report(exc)
        if args.test_models_report is not None:
            write_models_report(args.test_models_report, report)
        if summary:
            with open(summary, "a", encoding="utf-8") as fh:
                fh.write("### Test models\n\n" + render_models_report(report))
        return 1
    if decision.pr_selection() and (decision.run_tests or decision.devkit_families):
        if decision.families_only():
            decision.reasons.append("every changed product file is confined to its model families: the pr tier "
                                    "tests those families and the required models only (families_only), "
                                    "not one model of every other family")
        elif decision.unconfined or decision.devkit_everything:
            decision.reasons.append(f"not families_only: {decision.unconfined or 'every dev-kit engine is rebuilt'}")
        if decision.panel() == "model":
            decision.reasons.append("a model change that reaches beyond its families only through code no family "
                                    "owns: one stand-in model, qwen3:0.6b, tests that code in chat, api and "
                                    "prefix_cache beside the touched families and the new models (in prefix_cache "
                                    "the new models only), and no other suite runs its fixed models, serving's "
                                    "included (panel model, npu_test plan.py PANELS); the nightly tests every "
                                    "family")
        elif decision.panel():
            decision.reasons.append(f"every product test job's chat suite runs the {decision.panel()} panel (panel), "
                                    "not one model of every family; the nightly tests every family")
        elif decision.tier_block:
            decision.reasons.append(f"{decision.tier_block}: its reach is not known file by file, so the whole "
                                    "tier runs (no panel)")
    if decision.one_model_families():
        decision.reasons.append("reached through code every model of theirs runs alone (a frontend, an engine), not "
                                "their catalog entries: the pr tier tests one model of each of "
                                + ", ".join(sorted(decision.one_model_families())) + " (one_model_families)")
    picks, covered = decision.kernel_selection()
    if picks and decision.kernel_outputs is None:
        decision.reasons.append("reached through their kernels: the pr tier requires one model per family of "
                                "those that load a changed kernel, " + ", ".join(sorted(picks))
                                + ", downloaded whatever its size (kernel_models)")
    elif picks:
        decision.reasons.append("reached through their kernels: the pr tier requires the smallest model that "
                                "loads each changed kernel no model it tests anyway loads, downloaded whatever its "
                                "size (kernel_models): " + "; ".join(f"{m} for {', '.join(outputs)}"
                                                                     for m, outputs in sorted(picks.items())))
    if covered:
        decision.reasons.append("changed kernels that models the run tests anyway load (a family in full, a new "
                                "model): " + ", ".join(f"{output} ({m})" for output, m in sorted(covered.items())))
    if decision.unloaded_kernels():
        decision.reasons.append("changed kernels that no model a runner runs loads (an NPU catalog entry for a "
                                "runner's platform), so no test loads them: " + ", ".join(decision.unloaded_kernels()))
    # Here, not in decide: it decides nothing, and ci_select.py's compare
    # and the HRX pin's second decision would derive both sides' tables again.
    if git and files and any(FAMILY_TABLE_INPUTS.match(f) for f in files):
        decision.table_changes = family_table_changes(git, devkit_engines, load_catalog(head_catalog), args.repo)
    for reason in decision.reasons:
        print(f"changes: {reason}")
    report_table_changes(decision.table_changes,
                         os.environ.get("GITHUB_STEP_SUMMARY") if args.github_output else None)
    if decision.test_models is not None:
        report = models_line_report(decision, load_catalog(head_catalog), devkit_engines)
        for item in report["items"]:
            print(f"changes: Test models: not covered: {render_item(item)}")
        tokens = report_tokens(report)
        for row in report["api_line"]:
            text = (f"api on the {row['family']} family: the whole contract on {', '.join(row['full'])}"
                    + (f"; core cases on {', '.join(row['core'])}" if row["core"] else "")
                    + (f"; the response shape on {', '.join(row['shape'])}" if row["shape"] else ""))
            print(f"changes: Test models: {text}")
            # An annotation too: the run's checks show it while the NPU jobs
            # still run, where the pull request's comment comes only when the
            # whole run completes. It says how to keep the whole contract of
            # this family's first capped model, on the run's own line.
            how = full_api_how(tokens, [row])
            data = f"{text}.{' ' + how if how else ''}".replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::notice title=Test models::{data}")
        how = full_api_how(tokens, report["api_line"])
        if how:
            print(f"changes: Test models: {how[:1].lower()}{how[1:]}")
        if args.test_models_report is not None:
            write_models_report(args.test_models_report, report)
        if summary:
            with open(summary, "a", encoding="utf-8") as fh:
                fh.write("### Test models\n\nThe description's **Test models** line picks what every test job "
                         "tests, instead of the usual selection:\n\n" + render_models_report(report) + "\n")
    outputs = decision.outputs()
    for key, value in outputs.items():
        print(f"{key}={value}")
    if args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if not target:
            print("--github-output given but $GITHUB_OUTPUT is not set", file=sys.stderr)
            return 2
        with open(target, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in outputs.items())
    return 0


if __name__ == "__main__":
    # devkit_bench_select.py imports this module as changes: the same one,
    # so its ConfigError is the one main catches.
    sys.modules.setdefault("changes", sys.modules[__name__])
    sys.exit(main())
