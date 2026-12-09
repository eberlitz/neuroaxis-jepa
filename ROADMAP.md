# `noema` Roadmap — Construção em Marcos Concebíveis

Este roadmap quebra a arquitetura do `noema` em **7 marcos independentes**. Cada marco foi projetado para que você possa abrir `/home/eberlitz/projects/noema` em uma sessão com agentes de IA e delegar um marco completo com critérios objetivos de verificação.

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

## Milestone 5 — Currículo Completo de Aquisição de Segunda Língua (Português)
- **Objetivo:** Ensinar **português** ao sistema *sem* reconstruir os `ConceptId`s e sem apagar o inglês — validando o princípio de que idiomas são interfaces associativas sobre uma mesma camada conceitual.
- **Tarefas:**
  1. Alimentar um currículo progressivo de episódios multimodais e frases paralelas contextuais em `LanguageTag::pt()`.
  2. Permitir ao especialista sintático induzir padrões gramaticais próprios do português (ex.: ordem substantivo-adjetivo, preposições espaciais *"para"*, *"até"*, *"em"*).
  3. Testar transferência cruzada: ensinar um conceito novo apenas por texto em inglês e testar se associações visuais/portuguesas correspondentes emergem corretamente (e vice-versa).
- **Critério de sucesso:** O mesmo grafo conceitual responde coerentemente tanto a entradas em inglês quanto em português, com zero degradação de associações prévias.

---

## Milestone 6 — Política de Ações (Active Inference) & Inspector Visual (`egui`)
- **Objetivo:** Fechar o ciclo cognitivo completo (percepção → pensamento → ação interna/externa) e construir um "EEG visual" em tempo real.
- **Tarefas:**
  1. Implementar cabeça de política (*Actor-Critic* / *Active Inference*) sobre o Workspace decidindo autonomamente entre: continuar pensando (`InternalRuminate`), aprofundar busca na memória (`FocusAssociation`), armazenar episódio ou responder (`EmitConceptualResponse`).
  2. Construir gerador linguístico composicional baseado nos papéis sintáticos + conceitos ativos (substituindo o antigo "gerador de lero-lero" por fala ancorada em conceitos reais).
  3. Criar crate `noema-inspector` em **`egui` + `wgpu`** compartilhando o dispositivo Vulkan para visualizar em tempo real os slots do Workspace, grafo de ativações Hebbianas, *surprise* e histórico de épocas.
- **Critério de sucesso:** Agente rodando em loop contínuo interativo (CLI + UI `egui`) mantendo coerência conversacional e visualizando ativações ao vivo.
