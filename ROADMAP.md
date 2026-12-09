# `noema` Roadmap — Construção em Marcos Concebíveis

Este roadmap quebra a arquitetura do `noema` em **9 marcos independentes** (Milestones 0 a 8). Cada marco foi projetado para que você possa abrir `/home/eberlitz/projects/noema` em uma sessão com agentes de IA e delegar um marco completo com critérios objetivos de verificação.

---

## Milestone 0 — Fundação Vertical & Hardware Loop *(Concluído)*
- **Objetivo:** Provar a arquitetura completa ponta-a-ponta em **Rust puro + `burn` (Vulkan/`wgpu`)** na iGPU **AMD Radeon 8060S (Strix Halo)**.
- **Entregas:**
  - Workspace Cargo (`noema-core`, `noema-memory`, `noema-workspace`, `noema-cli`) com `jobs = 4` para proteger a RAM do sistema.
  - Identificadores conceituais agnósticos a idioma (`ConceptId`) desacoplados de palavras de superfície (`LanguageTag`).
  - `AssociativeMemory` com grafo Hebbiano online + buffer episódico *Modern Hopfield* + léxico inicial em inglês com definições, POS e protótipos visuais.
  - `WorkspaceModel` (Global Workspace multi-slot estabilizado com `LayerNorm` + preditor latente JEPA) treinável com `Autodiff` em GPU Vulkan.
  - `SyntacticLocationSpecialist` (indução zero-shot de localizações desconhecidas) e `MultimodalLanguageSpecialist` (vinculação cross-lingual de português `"praia"` via protótipo visual).
  - CLI `noema doctor` e `noema demo` + suíte de testes de invariantes cognitivos.

---

## Milestone 1 — Pipeline Real de Léxico & Grounding Multimodal *(Concluído)*
- **Objetivo:** Substituir o mini-léxico de semente por um dicionário real completo (Princeton WordNet 3.0) ancorado em imagens reais (CIFAR-100).
- **Entregas:**
  1. Crate `noema-ingest`: download e parsing streaming de **WordNet 3.0** (`117.659` synsets, definições, `lex_filenum`, ponteiros semânticos e tabelas de exceções morfológicas) e **CIFAR-100 Binary** (`50.000` imagens de treino + `10.000` de teste), com alinhamento determinístico 1-para-1 das 100 classes visuais aos synsets nominais do WordNet.
  2. Crate `noema-grounding`: `VisionBackbone` convolucional único compartilhado (`Conv2d` + `GroupNorm` + blocos residuais) + `DefinitionProjector` (lemas, glosas, POS e categoria semântica) projetando ambos no mesmo espaço **`256d`** via perda contrastiva dupla **InfoNCE** na Radeon 8060S.
  3. Hidratação completa (`hydrate_grounded_memory`) carregando ~`4.000` conceitos reais do WordNet, sinapses de hiperonímia/meronímia e protótipos visuais em `AssociativeMemory(256)` para o loop contínuo `grounded-demo`.
- **Critério de sucesso:** Top-5 > 60% em imagens inéditas de validação (`test.bin`) e definições com lema mascarado, mais `grounded-demo` rodando em `256d` sobre fotos reais.

---

## Milestone 2 — Memória Associativa em VRAM (32 GiB) & Consolidação "Sono" *(Concluído)*
- **Objetivo:** Escalar de dezenas para **100.000+ de conceitos** e episódios aproveitando os **32 GiB de VRAM** do Strix Halo.
- **Entregas:**
  1. `AssociativeMemory` refatorada com embeddings flat `[N * dim]`, sinapses indexadas por linha, traços episódicos (`EpisodicTrace`) com *prediction surprise* e desambiguação morfossintática (`resolve_lexeme_with_hint`, resolvendo `"walked"` diretamente para o verbo de movimento `walk`).
  2. `VramMemoryIndex` em `noema-workspace` mantendo **`100.010` conceitos (`100,67 MiB`)** e o buffer Modern Hopfield na VRAM da Radeon 8060S (`1,987 ms`/batch `Q=8`, **`4.026 queries/s`**) com leitura GPU→CPU fundida em passo único no `CognitiveEngine`.
  3. **Escalonamento homeostático** (`apply_homeostasis`), poda simétrica (`max_deg` reduzido de `671` para `48`) e **consolidação offline ("sono")** em sequências `SensoryInput::Idle` (`ConsolidateSleep`), validados em `bench-vram --concepts 100000 --epochs 100` com latência média de **`2,014 ms`** por época (`p95 = 1,671 ms`) e **4 ciclos de sono**, além do Ato 5 em `grounded-demo`.

---

## Milestone 3 — Treinamento Auto-Supervisionado do World Model (JEPA) *(Concluído)*
- **Objetivo:** Treinar o loop temporal multi-slot do Global Workspace em narrativas longas e sequências visuais sem colapso de representação.
- **Entregas:**
  1. `WorkspaceModel` multi-escala (`slot_embed` simetria quebrada, `keep_bias` de `-0.4` a `+2.0`, cabeça `pred_next` L2-normalizada e cabeça lenta `context_state` + checkpoints `.bpk`).
  2. Regularização **VICReg** pré-normalização (variância + covariância entre dimensões e ortogonalidade de Gram entre slots) com **BPTT truncado** (`chunk_len = 8`, `slots.detach()`) em `crates/noema-workspace/src/world_model.rs`.
  3. Subcomando `noema train-jepa` (`320` episódios de treino + `80` validação com WordNet + CIFAR-100 inédito, salvando `workspace_jepa_256d.bpk` carregado automaticamente em `grounded-demo`): queda validada de perda (`val_pred 1.0183 -> 0.5260`, `val_ctx 0.9669 -> 0.3642`), zero colapso (`slot_cos = 0.088`) e retenção de `kitchen`/`beach`/`sea` por `10–30` épocas seguidas com troca de cena (`21/21` testes passando e `2,342 ms`/época com 100k conceitos em VRAM).

---

## Milestone 4 — Especialistas Competitivos (RIMs) & Indução Zero-Shot Ampla *(Concluído)*
- **Objetivo:** Evoluir os especialistas atuais para módulos neurais independentes (*Recurrent Independent Mechanisms*) que competem via atenção esparsa Top-$k$ pelos slots do Workspace.
- **Entregas:**
  1. `RimSpecialistBank` em `crates/noema-workspace/src/rim.rs` com 4 células independentes sem compartilhamento de pesos (**`SyntacticRelational`**, **`SpatialVisual`**, **`CausalTemporal`**, **`SurpriseDetector`**), roteamento neural chave-valor + priors modais, mascaramento Top-2 inteiramente em tensores na GPU (zero *readback* intermediário), congelamento estrito do estado dos especialistas perdedores e atenção esparsa entre vencedores + checkpoints `.bpk`.
  2. Desambiguação morfossintática bidirecional e indução zero-shot multi-categoria para **`Location`**, **`PhysicalObject`**, **`Action`** e **`Property`** combinando padrões composicionais com pistas visuais multimodais (`specialists.rs` + `hydrate.rs` protegido contra homógrafos fechados do WordNet).
  3. Integração no `CognitiveEngine` com upload empacotado `[7, dim]` + readback único fundido (`3,471 ms`/época com **`100.069`** conceitos em VRAM), `train-rim` na CLI e Ato 3 multi-categoria em `grounded-demo`: **`val_top2 = 100,0%`**, uso equilibrado `[33%, 17%, 25%, 25%]` e **`40/40 (100,0%)`** de acurácia zero-shot em 40 frames sintáticos inéditos sobre WordNet 256d (`cos = 0,842`; `28/28` testes passando).

---

## Milestone 5 — Currículo Completo de Aquisição de Segunda Língua (Português) & Aprendiz de Frames Sintáticos *(Concluído)*
- **Objetivo:** Ensinar **português** ao sistema *sem* reconstruir os `ConceptId`s e sem apagar o inglês — validando o princípio de que idiomas são interfaces associativas sobre uma mesma camada conceitual — e substituir regras sintáticas fixas por um aprendiz auto-supervisionado agnóstico a idioma.
- **Entregas:**
  1. Suporte completo UTF-8 e morfologia portuguesa em [`noema-core`](crates/noema-core/src/lib.rs) / [`noema-memory`](crates/noema-memory/src/lib.rs), normalização L2 de `context_hint` na indução de conceitos e refinação de `Location` por hiperônimos do WordNet + prioridade de `MotionVerb` e âncora `"place"` em [`hydrate.rs`](crates/noema-grounding/src/hydrate.rs) sem invalidar `grounding_256d.bpk`.
  2. [`SyntacticFrameLearner`](crates/noema-workspace/src/frame_learner.rs) por idioma: classificador logístico multinomial treinado por mascaramento auto-supervisionado de tokens conhecidos (aprendendo ordem `Adj+Noun` no inglês e `Noun+Adj` + preposições `"para"`, `"até"`, `"em"`, `"no"`, `"na"`, `"pelo"`, `"pela"`, `"sobre"`, `"sob"` no português sem regras hardcoded) + desambiguação bidirecional agnóstica a idioma em [`specialists.rs`](crates/noema-workspace/src/specialists.rs).
  3. Currículo progressivo em 3 etapas ([`curriculum_pt.rs`](crates/noema-workspace/src/curriculum_pt.rs)) e CLI `noema train-pt --concepts 4000` (salvando `frame_learner_bilingual.json`, carregado automaticamente por `grounded-demo`): **`4.072 -> 4.072` conceitos (`0` duplicatas)**, **`15/15 (100,0%)` retenção de `ConceptId` em inglês** (`98,2%` overlap Stage 2 / `92,7%` pós-sono), **`6/6` alinhamento em PT**, **`36/40 (90,0%)` EN** e **`39/40 (97,5%)` PT** em frames inéditos (`cos = 0,843–0,844`), **`EN->PT = true | PT->EN = true`**, **`3,458 ms`/época** com `100.069` conceitos em VRAM (`33/33` testes passando e `0` avisos no `clippy`).

---

## Milestone 6 — Política de Ações (Active Inference) & Inspector Visual (`egui`) *(Concluído)*
- **Objetivo:** Fechar o ciclo cognitivo completo (percepção → pensamento → ação interna/externa) e construir um "EEG visual" em tempo real com persistência de sessões para ensino contínuo ao vivo.
- **Entregas:**
  1. [`ActiveInferencePolicy`](crates/noema-workspace/src/policy.rs) (*Actor-Critic* + prior de energia livre esperada $G(\pi)$) integrada ao readback único da GPU no `CognitiveEngine`, arbitrando autonomamente `InternalRuminate`, `FocusAssociation`, `StoreEpisode` e `EmitConceptualResponse` (treinada via `noema train-policy --epochs 25 --concepts 4000` com **`97,7%` de acurácia em validação** na Radeon 8060S, `policy_256d.bpk`).
  2. Gerador linguístico composicional ([`generator.rs`](crates/noema-workspace/src/generator.rs)) respeitando ordem `Adj+Noun` em inglês e `Noun+Adj` em português (`; recalling` / `; lembrando`), além de persistência atômica de memória associativa em CBOR + aprendiz sintático JSON ([`session.rs`](crates/noema-workspace/src/session.rs)) e REPL interativo `noema chat` (`/lang`, `/see`, `/teach`, `/sleep`, `/save`).
  3. Crate [`noema-inspector`](crates/noema-inspector/src/main.rs) em **`egui 0.37` + `eframe` + `wgpu 30`** compartilhando Vulkan na Radeon 8060S para visualizar em tempo real os 8 slots do Workspace, especialistas RIM Top-2, política *Active Inference*, *sparklines* (Energia, Surpresa JEPA, Energia Livre $F$), grafo Hebbiano interativo e painel de ensino multimodal ao vivo (`--smoke-test` validado com recarga de `4.073` conceitos, `39/39` testes passando, `0` avisos no `clippy` e **`3,666 ms`/época** @ `100.069` conceitos em VRAM).

---

## Milestone 7 — Conceitos Provisórios, Aprendizado Relacional Natural (`"X is a Y"`) & Categorias Emergentes no Sono *(Concluído)*
- **Objetivo:** Superar a ontologia fechada de 4 categorias permitindo que o `noema` admita incerteza em vigília, aprenda definições relacionais em linguagem natural, atualize vetores na VRAM incrementalmente e materializa novas categorias durante o sono com generalização zero-shot.
- **Entregas:**
  1. Ontologia aberta em [`noema-core`](crates/noema-core/src/lib.rs) (`CategoryId`, `EmergentCategory`, `ConceptNode::{provisional, emergent_category}`, `CognitiveAction::{LearnRelation, MaterializeCategory}`) e memória relacional em [`noema-memory`](crates/noema-memory/src/lib.rs) (`ConceptRelation`, `SavedFrameContext`, `induce_provisional_concept`, `induce_emergent_concept`, `induce_anchor_noun`, `learn_definitional_relation`, `discover_emergent_categories`, persistência CBOR v2 compatível com v1).
  2. Sincronização GPU in-place de linhas modificadas ([`VramMemoryIndex::sync_modified_rows`](crates/noema-workspace/src/vram_memory.rs)), extrator copular EN/PT `"X is a Y"` / `"X é um(a) Y"` (protegido contra pronomes como `"it is a quendel"` e contra poluição de frames de uso) e guarda epistêmica em `[MotionVerb] + <UNK> + [Determiner]` ([`specialists.rs`](crates/noema-workspace/src/specialists.rs)), além de expansão dinâmica para `4 + K` classes com replay contrastivo congelando as 4 classes base no [`SyntacticFrameLearner`](crates/noema-workspace/src/frame_learner.rs).
  3. Inspector visual ([`noema-inspector`](crates/noema-inspector/src/main.rs)) e `noema chat` atualizados com cor distinta para `SpatialRelation`, anéis de destaque para nós Provisórios/`Emergent`, legenda viva, arestas contextuais fracas (`> 0.015`), relações `is-a` destacadas, *tooltip* interativo no hover e `/inspect <palavra>`: `43/43` testes passando, `0` avisos no `clippy`, `--smoke-test` materializando `Emergent("direction")` (`2,59 ms`/passo, `4.077` conceitos recarregados) e `bench-vram` mantendo **`3,918 ms`/época** @ **`100.069`** conceitos em VRAM.

---

## Milestone 8 — Neurogênese & Poda Dinâmica de Especialistas no Sono *(Concluído)*
- **Objetivo:** Evoluir o `RimSpecialistBank` de um conjunto fixo de 4 células para um sistema capaz de criar novos especialistas automaticamente durante o sono quando acumular experiências surpreendentes não explicadas pelos módulos atuais, além de podar/fundir módulos redundantes.
- **Entregas:**
  1. Wrapper [`DynamicRimPool`](crates/noema-workspace/src/neurogenesis.rs) (`M = 4 + K` células) envolvendo `RimSpecialistBank` em [`CognitiveEngine`](crates/noema-workspace/src/engine.rs) com 100% de compatibilidade com o checkpoint base (`rim_specialists_256d.bpk`), matrizes de chave/centróide cacheadas em VRAM (`[d_k, k_dyn]` / `[d, k_dyn]`), roteamento Top-2 vetorizado sem *readbacks* intermediários e congelamento estrito dos `M - 2` especialistas não selecionados.
  2. **Detecção de lacuna na vigília (`observe_awake_step`):** Buffering seletivo em `novelty_buffer` apenas para experiências verdadeiramente não explicadas (OOD visual com fraca correspondência direta `< 0.45`, vocabulário desconhecido/provisório/emergente ou baixa confiança real `< 0.48`), preservando `0` falsos disparos em fluxos familiares (`bench-vram`, `grounded-demo`).
  3. **Neurogênese isolada & homeostase no sono (`sleep_neurogenesis_and_pruning`):** Clusters semânticos recorrentes instanciam e treinam via AdamW em GPU apenas a nova célula `DynamicRimCellModule` (congelando os 4 especialistas base e aplicando repulsão de chave + contraste anti-sequestro sobre *replay* familiar), com persistência atômica `dynamic_rims.json` + `.bpk` em [`session.rs`](crates/noema-workspace/src/session.rs), ações `SpawnSpecialist`/`PruneSpecialist` em [`noema-core`](crates/noema-core/src/lib.rs), fusão por redundância (`redundant_merge`) e poda por ociosidade (`underutilized`).
  4. **Validação em GPU (`AMD Radeon 8060S` Vulkan):** `46/46` testes passando, `0` avisos no `clippy`, `noema neurogenesis-demo` criando `Rim1("sonar_echo")` no sono em **`607,5 ms`** com **`4/4` Top-2** no novo domínio (`0` sequestro do baseline), latência estável de **`2,34 ms`/passo** e poda automática após privação prolongada; `noema-inspector --smoke-test` (`2,41 ms`/passo) e `bench-vram` (`3,613 ms`/época @ `100.069` conceitos em VRAM) validados.

---

## Milestone 9 — Plasticidade Neural Contínua no Sono (JEPA + Política Active Inference) *(Concluído)*
- **Objetivo:** Permitir que o modelo de mundo (`WorkspaceModel` JEPA) e a política decisória (`ActiveInferencePolicy`) adaptem continuamente seus pesos neurais a partir das experiências vivas e do feedback do usuário durante o sono (`ConsolidateSleep`), sem esquecimento catastrófico nem degradação do loop em VRAM.
- **Entregas:**
  1. Motor [`SleepPlasticityEngine`](crates/noema-workspace/src/plasticity.rs) acoplado ao [`CognitiveEngine`](crates/noema-workspace/src/engine.rs) capturando janelas temporais em vigília (filtradas por novidade real `direct_top_strength < 0,60`, vocabulário desconhecido ou conceito provisório/emergente) e feedback explícito ao vivo (`/good`, `/bad`, `/prefer <ruminate|focus|store|respond>` no `noema chat` e botões no `noema-inspector`), além da ação [`CognitiveAction::ConsolidateNeuralWeights`](crates/noema-core/src/lib.rs) e verbalização EN/PT em [`generator.rs`](crates/noema-workspace/src/generator.rs).
  2. **Mixed-Replay + Anchor Distillation com Rollback:** Durante o sono, consolida `WorkspaceModel` via BPTT + VICReg e destilação por cosseno com *readback* em lote sobre âncoras hebbianas protegidas (`base_jepa_anchors` + *replay* recente), e consolida `ActiveInferencePolicy` via entropia cruzada ponderada + destilação KL contra reservatório de 96 amostras-âncora (`lambda_policy_distill = 1,45`, guarda `max_policy_kl = 0,20`).
  3. **Persistência neural de sessão & validação em GPU:** [`session.rs`](crates/noema-workspace/src/session.rs) salva e restaura `workspace_jepa.bpk` + `policy.bpk` + especialistas dinâmicos (`load_session_neural_state_into_engine`). Validado com **`49/49` testes passando**, **`0` avisos no `clippy`**, `noema plasticity-demo` reduzindo surpresa cíclica inédita (**`1,452 -> 1,262`**), elevando a ação ensinada `FocusAssociation` ao Top-1 (**`0,270 -> 0,498`**) com **`88,3%`** de retenção em validação, `noema-inspector --smoke-test` (`2,60 ms`/passo) e `bench-vram` em **`3,605 ms`/época** @ **`100.069`** conceitos em VRAM.
