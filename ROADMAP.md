# `noema` Roadmap — Construção em Marcos Concebíveis

Este roadmap organiza o desenvolvimento do `noema` em **duas fases** de marcos verificáveis:

- **Fase 1 — Núcleo Cognitivo & Plasticidade (Milestones 0–9)** *(Concluída)*: provou a arquitetura em Rust puro + Vulkan na Strix Halo, dicionário WordNet + grounding visual 256d, VRAM para 100k+ conceitos, JEPA com VICReg/BPTT, especialistas competitivos RIM com neurogênese dinâmica no sono, aquisição bilíngue auto-supervisionada (`en` + `pt`), política *Active Inference*, Inspector EEG, ontologia aberta e plasticidade neural contínua durante o sono.
- **Fase 2 — Mente Multimodal Aberta, Loop Contínuo Real & Pipelines de Saída (Milestones 10–14)** *(Milestones 10–11 Concluídos · M12–M14 Planejados)*: alinha o sistema integralmente à sua visão arquitetural — gramática/léxico como acelerador de treino (não muleta permanente), **um pipeline de entrada dedicado por modalidade** seguindo o mesmo desenho em 4 estágios (text, image, video, audio, motor, sensores) com **indução automática de conceitos sem nome** unificados apenas durante o sono, e um **loop interno sem fim** alimentando **pipelines de saída desacoplados**.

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

---

# Fase 2 — Mente Multimodal Aberta, Loop Contínuo Real & Pipelines de Saída (Milestones 10–14)

> **Princípios Arquiteturais da Fase 2:**
> 1. **Gramática como acelerador de treino:** A hidratação de dicionário e o `SyntacticFrameLearner` reduzem o custo de *bootstrap*, mas o raciocínio conceitual nunca deve depender de linguagem verbal.
> 2. **Um pipeline de entrada por modalidade com o mesmo desenho de alto nível:** Texto, imagem, vídeo, áudio, motores e sensores eletrônicos possuem seus próprios *pipelines* front-end seguindo 4 etapas idênticas (*Pré-processar → Codificar em `256d` → Casar protótipo da modalidade ou induzir `ConceptId` sem nome → Emitir `SensoryFrame`*). Conceitos sem palavras nascem imediatamente; conceitos duplicados entre modalidades coexistem até que o sono prove identidade (`UnifyConcepts`).
> 3. **Loop infinito dirigindo pipelines de saída independentes:** A linha contínua de pensamento roda de forma assíncrona e contínua, enquanto *pipelines* de saída dedicados (Linguagem, Atuadores/Motores, Curiosidade, EEG UI) observam o fluxo interno e decidem quando agir ou silenciar via *Active Inference*.
> 4. **MVP Incremental & Extensão Sem Retreino do Zero (`256d` Estável):** Manter `DEFAULT_CONCEPT_DIM = 256` e todos os 5 checkpoints pré-treinados existentes (`grounding_256d.bpk`, `workspace_jepa_256d.bpk`, `rim_specialists_256d.bpk`, `policy_256d.bpk`, `frame_learner_bilingual.json`) + sessões CBOR reutilizáveis ao longo dos Milestones 10–14 via *wrappers*, *schemas* retrocompatíveis e adaptadores modais leves (`modality -> 256d`). Só retreinar o núcleo do zero se as dimensões internas ou *layouts* centrais do `WorkspaceModel` mudarem intencionalmente.

---

## Milestone 10 — Pipelines de Entrada por Modalidade, Conceitos Sem Nome & Unificação no Sono *(MVP End-to-End · Zero Retrain · Concluído)*
- **Objetivo:** Substituir o enum rígido de entradas por *pipelines* modais extensíveis (`Text`, `Vision`, `Audio`, `Video`, `Motor`, `Sensor`), permitir que qualquer percepção inédita crie um conceito puramente sensorial sem nome verbal (mesmo se uma palavra para o mesmo referente já existir) e unificar conceitos equivalentes apenas após evidência consolidada durante o sono.
- **Entregas realizadas:**
  1. Definido [`ModalityId`](crates/noema-core/src/lib.rs) extensível (`text`, `vision`, `audio`, `video`, `motor`, `sensor`, custom tags), `SensoryFrame`, `SensoryInput::{PerceptualFrame, MultiFrame}`, `CognitiveAction::{InducePerceptualConcept, UnifyConcepts}` e o trait [`InputPipeline`](crates/noema-workspace/src/input_pipeline.rs) com implementações simétricas em 4 estágios (`TextInputPipeline`, `VisionInputPipeline`, `AudioInputPipeline`, `SensorInputPipeline`).
  2. Evoluída [`AssociativeMemory`](crates/noema-memory/src/lib.rs) com `modality_prototypes` (`HashMap<(ConceptId, ModalityId), Vec<f32>>`), `merged_into`, `IdentityEvidence`, indução automática de conceitos sem nome (`nameless = true`) via `match_or_induce_perceptual_concept`, acumulação segura de co-ativação/identidade explícita (`teach_identity`), e persistência CBOR v3 retrocompatível com v1/v2 + sincronização in-place de linhas zeradas na VRAM (`embedding_row_count`).
  3. Implementado `UnifyConcepts` no `ConsolidateSleep`, comando GPU `noema modality-demo`, comandos `/sense` e `/unify` no `noema chat` e controles de frames perceptuais/identidade + badges para conceitos sem nome no `noema-inspector`.
- **Resultados verificados (Radeon 8060S Vulkan):** `modality-demo` cria `C4073` (vision) e `C4074` (audio) sem nome, os mantém separados na vigília (`nameless_count=2`), unifica ambos em `C101 ('beach')` no sono com `modalities=[audio, text, vision]` e reativa `'beach'` em sondas pós-sono somente de visão ou áudio com recarga CBOR v3 (`52/52` testes, `0` avisos do `clippy`, `bench-vram` `100.069` conceitos em `3,624 ms`/época).

- **Política de Retreino & Escopo MVP:** **Zero retreino do zero** — reutilizou integralmente os 5 checkpoints `256d` existentes e sessões CBOR v3 compatíveis com v1/v2.

---

## Milestone 11 — Loop Contínuo em Tempo Real ("Stream Endless") & Pipelines de Saída Modais *(Runtime MVP · Zero Retrain · Concluído)*
- **Objetivo:** Evoluir o `noema` de chamadas síncronas por turno para um runtime contínuo em tempo real rodando em ciclo próprio, alimentando *pipelines* de saída independentes a partir do fluxo interno de consciência.
- **Entregas realizadas:**
  1. Contratos puros [`ThoughtState`](crates/noema-core/src/lib.rs), `SpeechOutput`, `MotorActionKind`/`MotorCommand`, e `EegPacket`/`EegGraphSnapshot` em `noema-core`; runtime contínuo [`CognitiveRuntime`](crates/noema-workspace/src/runtime.rs) + `RuntimeHandle` em *thread* neural dedicada (`"noema-cognitive-loop"`) com coalescência de frames (`MultiFrame`), ritmo fixo (`next_tick_at` / `0.0 Hz` contínuo), sono orgânico durante `Idle` e consulta/persistência sem travamentos.
  2. Trait [`OutputPipeline`](crates/noema-workspace/src/output_pipeline.rs) + `OutputSubscriber` com **`LanguageOutputPipeline`** (inibição de silêncio na ruminação pura e cooldown anti-repetição), **`MotorActuatorOutputPipeline`** (projeção determinística contínua em `[-1, 1]^3`, `Explore`, `Approach`, `OrientFocus`, e `Rest` no sono) e **`EegOutputSubscriber`**, além do comando `noema stream-demo` e migração completa do [`noema-inspector`](crates/noema-inspector/src/main.rs) (controles `Play/Pause`, `2/5/10/20 Hz` e leitores de saída ao vivo sem acesso direto à engine).
- **Resultados verificados (Radeon 8060S Vulkan):** `noema stream-demo` recebe entradas concorrentes (`Utterance` + `VisionFrame` + `AudioFrame`) a `15 Hz`, mantém `rumination_speech_leaks = 0` durante ruminação autônoma até `ConsolidateSleep` (`MotorActionKind::Rest`), responde à interrupção de vigília e sustenta `31` épocas contínuas com os 3 *pipelines* ativos em **`steady_step_ms = 2,785 ms`** (`mean = 2,799 ms`), com `--smoke-test` validando recarga via `CognitiveRuntime` (`3,66 ms`/passo), `55/55` testes, `0` avisos do `clippy` e `bench-vram` em `3,871 ms`/época (`100.069` conceitos).

- **Política de Retreino & Escopo MVP:** **Zero retreino do zero** — envolveu o `CognitiveEngine` atual no `CognitiveRuntime` com `OutputPipeline`s plugáveis, preservando integralmente os 5 `.bpk`/`.json` e sessões existentes.

---

## Milestone 12 — Encoders Perceptuais Reais (Imagem HD, Áudio, Vídeo & Sensores) + Plasticidade Perceptual no Sono *(Treino Só nos Adaptadores · Planejado)*
- **Objetivo:** Superar o limite de miniaturas CIFAR-100 `32×32` conectando *pipelines* reais de imagem/vídeo (`.png`/`.jpg`/webcam), espectrogramas de áudio e séries numéricas de motores/sensores eletrônicos, com plasticidade online durante o sono.
- **Tarefas:**
  1. Implementar `VisionFileOrFramePipeline` (encoder por patches/multiresolução para fotos e frames de vídeo arbitrários mapeando vistas repetidas do mesmo objeto ao mesmo agrupamento perceptual antes da nomeação), `AudioSpectrogramPipeline` e `SensorTelemetryPipeline` (leituras numéricas de motores/sensores físicos).
  2. Estender [`SleepPlasticityEngine`](crates/noema-workspace/src/plasticity.rs) com *mixed-replay* e destilação por âncoras para adaptar projeções dos encoders perceptuais durante o sono sem esquecer conceitos prévios.
- **Critério de sucesso:** Apresentar fotos inéditas em alta resolução ou fluxos sintéticos/reais de áudio e sensores cria conceitos sem nome estáveis (vistas diferentes acertam o mesmo `ConceptId`), preserva `> 85%` de retenção nas âncoras após plasticidade no sono e unifica múltiplos sentidos em conceitos multimodais completos.

- **Política de Retreino:** **Treino apenas nos adaptadores modais** (`modality -> 256d` alinhados ao espaço latente já treinado), preservando os pesos centrais de Workspace/JEPA/RIM/Policy e memórias vivas existentes.

---

## Milestone 13 — Decodificador Neural de Fala ("Área de Broca"), Curiosidade Ativa & Léxico Limpo em Larga Escala *(Extensão Aditiva · Planejado)*
- **Objetivo:** Substituir os templates de [generator.rs](crates/noema-workspace/src/generator.rs) por um *pipeline* de saída linguístico aprendido e flexível (mantendo gramática como *bootstrap*), habilitar perguntas espontâneas e Q&A fundamentado em memória, e escalar o léxico padrão com exibição canônica limpa.
- **Tarefas:**
  1. Substituir/aumentar o gerador de templates por um **Decodificador Neural Leve de Pensamento-para-Texto** (`LanguageOutputPipeline`) que lê `[context_state, conceitos ativos, relações]` (e verbaliza conceitos sem nome com incerteza ou curiosidade até serem nomeados/unificados).
  2. Adicionar **`CognitiveAction::AskQuestion`** (curiosidade disparada por *Active Inference* diante de conceitos provisórios ou sem nome recorrentes) e **Q&A fundamentado** respondendo consultas sobre o grafo relacional e episódios armazenados (*"o que é towards?"*, *"o que você viu antes?"*).
  3. Escalar a sessão interativa padrão de `4.072` para `30.000–100.000` conceitos WordNet com cache rápido em disco e corrigir ordenação canônica de lemas de exibição (exibindo `"walk"` / `"open"` em vez de sinônimos raros como `"take_the_air"` / `"open_up"`).
- **Critério de sucesso:** O `noema` compõe respostas naturais em EN/PT diretamente do pensamento latente (atualizando automaticamente quando conceitos sem nome são unificados), faz perguntas quando encontra objetos desconhecidos, responde Q&A sobre memória episódica/relacional e inicia em `< 3s` com dezenas de milhares de conceitos em VRAM.

- **Política de Retreino:** **Extensão aditiva a jusante (*downstream*)** — adiciona decodificador de fala, `AskQuestion`, Q&A e cache de léxico sem invalidar ou retreinar o núcleo conceitual/JEPA existente.

---

## Milestone 14 — Ambiente Sensório-Motor Fechado ("Corpo" Interativo) *(Adaptação Online · Planejado)*
- **Objetivo:** Fechar o ciclo completo percepção → pensamento contínuo → ação física → nova percepção (o núcleo científico final das anotações de 2016) em um mundo 2D interativo e/ou ponte física de hardware/sensores.
- **Tarefas:**
  1. Construir um **mundo simulado 2D interativo** (e ponte opcional UDP/JSON/serial para sensores e motores reais) onde as saídas do `MotorActuatorOutputPipeline` alteram posição, foco visual e contato no próximo frame dos *pipelines* de entrada.
  2. Treinar e adaptar continuamente o JEPA (`WorkspaceModel`) e a política (*Active Inference*) para prever consequências sensoriais das próprias ações motoras, explorando objetos desconhecidos e navegando por metas aprendidas online.
- **Critério de sucesso:** Ao explorar um ambiente inédito sem rótulos prévios, o `noema` forma conceitos espaciais/objetuais sem nome por experiência ativa, reduz a surpresa preditiva pós-ação durante o sono (`Plasticity`) e seleciona ações que reduzem energia livre esperada $G(\pi)$ para atingir metas no ambiente.
- **Política de Retreino:** **Adaptação contínua online** — o cérebro já treinado entra no ambiente 2D/sensório-motor diretamente e aprende via Neurogênese (M8), Plasticidade no Sono (M9) e Unificação (M10), sem retreinar do zero.
