# Origem Conceitual — Anotações Originais (Janeiro de 2016)

Este documento preserva na íntegra as anotações de **janeiro de 2016** que deram origem ao projeto **`noema`** (do grego *νόημα* — o conteúdo conceitual sustentado na consciência, independente das palavras usadas para expressá-lo) e mapeia cada intuição para os módulos do repositório.

---

## Texto Original (Janeiro de 2016)

> Identificar localizações de um texto
>
> pegar uma porção de textos e pre-identificar o que caracteriza em uma localização (não possui amostras para isso)
>
> obter as informações de um dicionario com a definição de cada palavra e o que ela é “subjetivo, adverbio etc.”.
> obter textos e mapear cada palavra para o que ela é. Obter um conjunto de composições possiveis. artigo subjetivo adjeverbio preposição etc;.... (isso já seria o suficiente para um gerador de lero lero)
>
> cada palavra tem definição do dicionario, pode ter imagens associadas (ou um modelo do que é se classifica com a imagen desta palavra)
>
> quando o sistema recebe uma palavra isso faz com que ele carregue para o contexto informações de forma associativa. (portanto ver como armazenar informação na forma de NN)
>
> Sistema esta sempre em loop;
> Sistema possui entradas/dados e saídas/ações
>
> sistema possui um contexto primario temporal que representa um stream de consciencia.
>
> contexto é modificado por epocas
> uma epoca é dada pelo processamento de entradas e contexto atual o qual gera um determinado resultado, resultado este será o novo contexto o qual também pode ativar saídas de ações.
>
> processamento deverá ser dividido conforme especialidades, mais linkado com o tipo de entrada.
>
> como é feito a classificação em massa de diferentes tipos de imagens? uma RN para cada tipo?

---

## Mapeamento: Notas de 2016 → Arquitetura `noema`

| Nota de 2016 | Equivalente Moderno em IA | Implementação em `noema` |
|---|---|---|
| *"Identificar localizações de um texto... não possui amostras para isso"* | Indução zero-shot via estrutura sintática e expectativas semânticas | `SyntacticLocationSpecialist` (`crates/noema-workspace/src/specialists.rs`) + `AssociativeMemory::induce_concept` (`crates/noema-memory/src/lib.rs`) |
| *"dicionario com a definição de cada palavra e o que ela é... composições possiveis"* | Léxico estruturado + classes gramaticais (*POS*) ligadas a nós conceituais | `PartOfSpeech`, `ConceptNode` (`crates/noema-core/src/lib.rs`) e `seed_english_lexicon` (`crates/noema-memory/src/lib.rs`), expandido para WordNet completo no Milestone 1 |
| *"cada palavra tem definição... pode ter imagens associadas"* | *Multimodal Grounding* no mesmo espaço latente (estilo CLIP/SigLIP) | `visual_prototypes` + `match_visual_prototype` em `noema-memory`, mais `MultimodalLanguageSpecialist` |
| *"recebe uma palavra... carregue para o contexto informações de forma associativa"* | Memória associativa neural (grafos Hebbianos + *Modern Hopfield Networks*) | `AssociativeMemory` (`crates/noema-memory/src/lib.rs`): grafo Hebbiano online + buffer episódico Hopfield |
| *"sempre em loop... stream de consciencia... modificado por epocas"* | *Global Workspace Theory* + modelo de mundo recorrente (*JEPA*) | `WorkspaceModel` + `CognitiveEngine::step` (`crates/noema-workspace/src/model.rs`, `engine.rs`) |
| *"processamento dividido conforme especialidades, linkado com o tipo de entrada"* | Módulos especialistas / *RIMs* (*Recurrent Independent Mechanisms*) | `crates/noema-workspace/src/specialists.rs` (expansão competitiva no Milestone 4) |
| *"entradas/dados e saídas/ações... novo contexto pode ativar saídas de ações"* | Política de ações internas (ruminação/foco) e externas | `SensoryInput` e `CognitiveAction` em `noema-core` (política Actor-Critic completa no Milestone 6) |
| *"classificação em massa de diferentes tipos de imagens? uma RN para cada tipo?"* | **Não** — um único *backbone* visual compartilhado projeta imagens no mesmo espaço vetorial dos conceitos/definições | `VisualPrototype` / `MultimodalEpisode` em `noema-core` + encoder visual compartilhado no Milestone 1 |
