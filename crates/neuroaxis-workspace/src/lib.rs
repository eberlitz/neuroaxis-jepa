//! Burn-powered Global Workspace loop, JEPA latent world-model predictor,
//! competitive RIM specialists, and VRAM associative index.

pub mod audio_dual_stream;
pub mod audio_env_v2;
pub mod audio_spatial;
pub mod blackboard;
pub mod blackboard_bench;
pub mod brain_code_bench;
pub mod camera;
pub mod code_brain;
pub mod code_eye;
pub mod code_sandbox;
pub mod concept_arc_bench;
pub mod concept_runtime;
pub mod list_string_bench;
pub mod wic_v2;
pub mod object_graph;
pub mod object_graph_synth;
pub mod open_visual_bench;
pub mod dorsal_3d;
pub mod m36d_io;
pub mod physics_slots;
pub mod video_concepts;
pub mod visual_micro_kernel;
pub mod visual_mind;
pub mod pillar2_bench;
pub mod pillar2b_bench;
pub mod pillar3_bench;
pub mod self_healing_bench;
pub mod temporal_span_qa;
pub mod workspace_agent_bench;
pub mod construction_bank;
pub mod curriculum_pt;
pub mod daemon;
pub mod decoders;
pub mod declarative_index;
pub mod deep_sleep;
pub mod dedicated_realizer;
pub mod dialogue_bench;
pub mod dialogue_fluid_bench;
pub mod dialogue_stress_bench;
pub mod discourse;
pub mod discourse_director;
pub mod discourse_planner;
pub mod embodied;
pub mod encoder_alignment;
pub mod engine;
pub mod episodic_bench;
pub mod eval;
pub mod eval_frontier;
pub mod frame_learner;
pub mod fusion_hygiene;
pub mod generator;
pub mod grammar_rules;
pub mod hardware_bridge;
pub mod imagination_renderer;
pub mod inner_voice;
pub mod input_pipeline;
pub mod ipc;
pub mod jepa1;
pub mod jepa_geom;
pub mod l3_immersion;
pub mod m138_sft_gen;
pub mod l3_immersion_bench;
pub mod language_learner;
pub mod m64_bench;
pub mod mcp;
pub mod model;
pub mod multimodal_monitor;
pub mod neural_encoders;
pub mod neural_voice;
pub mod neurogenesis;
pub mod output_pipeline;
pub mod output_router;
pub mod perceptual;
pub mod perceptual_adapter;
pub mod planner;
pub mod plasticity;
pub mod plausibility_train;
pub mod policy;
pub mod prosody;
pub mod abstraction_bench;
pub mod qa;
pub mod reactive;
pub mod realizer_train;
pub mod reasoning;
pub mod retention_gate;
pub mod rim;
pub mod robotics_train;
pub mod runtime;
pub mod scientist;
pub mod scientist_bench;
pub mod sense_head_train;
pub mod session;
pub mod soak;
pub mod social_abstract_bench;
pub mod sound_imagination;
pub mod speak_planner;
pub mod specialists;
pub mod speaker_encoder;
pub mod speech_decoder;
pub mod speech_stream;
pub mod style_consolidation;
pub mod system1;
pub mod text_multiview;
pub mod text_planes;
pub mod text_train;
pub mod thought_bench;
pub mod thought_realizer;
pub mod thought_realizer_bench;
pub mod tom;
pub mod tom_bench;
pub mod trimodal_pretrain;
pub mod vision_bind;
pub mod vision_dual_tower;
pub mod vram_memory;
pub mod voice_synth;
pub mod web_cockpit;
pub mod wernicke;
pub mod world_model;

pub use blackboard::{
    BlackboardEvidence, BlackboardMetrics, CognitiveBlackboard, ContradictionFlag, PeerId,
    PeerPriorKind, VerificationProof, VerifiedGridState, VerifiedSolution, canonical_task_key,
    score_critical_path_eig,
};
pub use blackboard_bench::{
    BlackboardBenchConfig, BlackboardBenchReport, BlackboardDomainAb,
    print_blackboard_bench_report, run_blackboard_bench,
};
pub use style_consolidation::{
    FtpoTrainConfig, FtpoTrainReport, ches_token_cosine, train_ftpo_guardrail_lora,
};
pub use social_abstract_bench::{
    SocialAbstractBenchConfig, SocialAbstractBenchReport, print_social_abstract_bench_report,
    run_social_abstract_bench,
};
pub use thought_realizer::{
    FaithfulnessReport, LocalBrocaConfig, LocalBrocaEndpoint, LocalBrocaRealizer,
    RealizedUtterance, ThoughtIrDebugRealizer, ThoughtIrDecoderStats, ThoughtIrRealizer,
    ThoughtIrRoutedDecoder, ThoughtRealizerBackend, build_dumb_mouth_prompts, strip_think_tags,
    verify_realization_faithfulness,
};
pub use dedicated_realizer::{
    DedicatedNeuralRealizer, DedicatedRealizerConfig, DedicatedRealizerDeviceMode,
    default_m126_realizer_paths,
};
pub use m138_sft_gen::{
    M138CandidateSpeakRecord, M138DistilledSpeakRecord, M138FilterReport,
    filter_m138_distilled_pairs, generate_m138_conversational_candidates,
    write_m138_candidates_jsonl,
};
pub use realizer_train::{
    CandidateIrRecord, DistilledPairRecord, M126FilterReport, build_m126_bpe_tokenizer,
    build_m126_stage1_content_given_pack, filter_m126_distilled_pairs,
    generate_m126_candidate_irs, import_canonical_fp32_to_bpk, train_realizer_lora_pack,
    write_candidate_irs_jsonl,
};
pub use thought_realizer_bench::{
    BrainIrAudit, CfParityReport, JabberParityReport, M126_REALIZER_SUITE_VERSION,
    RealizerBenchConfig, RealizerBenchReport, RealizerCaseSample, RealizerCategoryStats,
    RealizerLangStats, ThoughtRealizerCase, audit_brain_thought_irs, build_m126_cf_parity_suite,
    build_m126_heldout_thought_ir_suite, build_m126_jabber_parity_suite,
    print_realizer_bench_comparison, print_realizer_bench_report,
    run_m126_anti_memorization_probes, run_realizer_bench,
};
pub use concept_arc_bench::{
    ConceptArcArmMetrics, ConceptArcBenchConfig, ConceptArcBenchReport, ConceptArcCborProbe,
    ConceptArcContaminationAudit, ConceptArcGroupStats, ConceptArcNoiseProbe,
    ConceptArcSampleOutput, ConceptArcSplit, ConceptArcTask, ConceptArcThoughtIrAudit,
    DEFAULT_CONCEPT_ARC_CORPUS_DIR, Grid, GridOp, GridPair, GridPrimitiveRegistry, GridState,
    InventedConceptSummary, MAX_GRID_DIM, MacroAction, SynthesisResult, SynthesizedProgram,
    compile_macro_actions, encode_dataflow_trace, load_concept_arc_corpus,
    print_concept_arc_bench_comparison, print_concept_arc_bench_report,
    resolve_concept_to_ops, run_concept_arc_bench, run_concept_arc_bench_on_tasks,
    run_concept_arc_noise_probe, split_concept_arc_tasks, synthesize_grid_program,
};
pub use trimodal_pretrain::{
    StaticAudioAnchor, StaticVisionAnchor, TriModalEpochReport, TriModalPreparedClip,
    TriModalSigLipParams, TriModalTrainConfig, TriModalTrainResult, build_m121_audio_env_meta,
    calibrate_audio_gate_from_train_splits, compute_temporal_violation_loss, evaluate_trimodal_val,
    prepare_trimodal_clip, rgb_u8_to_chw_norm, train_trimodal_sync,
};
pub use audio_dual_stream::{
    AUDIO_ENV_CKPT_BASENAME, AUDIO_GATE_FEATURE_DIM, AudioEnvEncoderMeta, AudioGateDecision,
    AudioStreamGate, AudioStreamGateConfig, DualStreamAudioOutput, EnvAudioEpochReport,
    EnvAudioTrainConfig, EnvironmentalAudioEncoder, Fsd50kLabeledSample,
    evaluate_fsd50k_multilabel, extract_audio_gate_features, load_fsd50k_labeled_mels,
    mix_log_mels_0db, train_environmental_audio_encoder,
};
pub use audio_spatial::{
    ACOUSTIC_DETAIL_MAX_PCM, ACOUSTIC_DETAIL_MEL_BANDS, ACOUSTIC_DETAIL_TIME_FRAMES,
    AcousticDetailBank, AcousticDetailEntry, Audio3PlaneBurstAccumulator, Audio3PlaneOutput,
    AudioFocusTarget, AudioSpatialCue, DEFAULT_ACOUSTIC_DETAIL_CAPACITY,
    PERCEPTUAL_AUDIO_SPATIAL_FEAT_DIM, PipewireMicSource, absent_spatial_embedding,
    compute_audio_vad_rms, extract_audio_focus_frame, extract_fine_log_mel_24x16,
    extract_spatial_audio_cue, pcm_bytes_to_audio_buffer,
};
pub use curriculum_pt::{
    BilingualEvaluationReport, EnglishBaselineSnapshot, PortugueseCurriculumReport,
    capture_english_baseline, evaluate_bilingual_transfer, portuguese_zero_shot_unseen_test_frames,
    run_portuguese_curriculum,
};
pub use decoders::{
    ElectricalChannelSpec, ElectricalDecoderStats, ElectricalSignalConfig, ElectricalSignalDecoder,
    LatentSoftPromptProjector, LlmTalkerBridge, LlmTalkerConfig, LlmTalkerEndpoint,
    LlmTalkerRequest, LlmTalkerResponse, LlmTalkerStats, MockUnixTalkerHandle,
    spawn_mock_unix_talker_server,
};
pub use declarative_index::{DeclarativeMemoryIndex, ensure_permissive_commonsense_cache};
pub use deep_sleep::{
    DeepSleepConfig, DeepSleepDistiller, DeepSleepReport, GroundedAnchorSample, RoleDistillExample,
    SpeechDistillSample, role_prototype_vec,
};
pub use dialogue_bench::{
    DEFAULT_DIALOGUE_SUITE_PATH, DialogueBenchConfig, DialogueBenchReport, DialogueLangStats,
    NoisyDialogueBenchReport, evaluate_noisy_dialogue_bench, print_dialogue_bench_comparison,
    print_dialogue_bench_report, print_noisy_dialogue_bench_comparison,
    print_noisy_dialogue_bench_report, run_dialogue_bench, run_dialogue_live_session_check,
};
pub use dialogue_fluid_bench::{
    DialogueFluidBenchReport, DialogueFluidBrainMetrics, DialogueFluidCategory,
    DialogueFluidRealizerMetrics, DialogueFluidScenario, DialogueFluidTurnResult,
    DialogueFluidTurnSpec, M138_DIALOGUE_FLUID_SUITE_VERSION, build_m138_dialogue_fluid_suite,
    dialogue_fluid_eval_dedup_texts, print_dialogue_fluid_comparison,
    print_dialogue_fluid_report, run_dialogue_fluid_bench,
};
pub use dialogue_stress_bench::{
    DialogueStressFailureSample, DialogueStressLangStats, DialogueStressReport,
    DialogueStressTurn, M143_DIALOGUE_STRESS_SUITE_VERSION, build_m143_dialogue_stress_suite,
    print_dialogue_stress_report, run_dialogue_stress_bench,
};
pub use wernicke::{
    WERNICKE_CHECKPOINT_REL, WERNICKE_META_REL, WernickeConfig, WernickeHead, WernickeMeta,
    WernickePrediction, WernickeSpanRole, WernickeTrainConfig, WernickeTrainReport,
    compute_macro_f1, load_wernicke_from_path, train_wernicke,
};
pub use discourse_director::{
    DISCOURSE_DIRECTOR_CHECKPOINT_REL, DISCOURSE_DIRECTOR_MAX_HORIZON,
    DISCOURSE_DIRECTOR_META_REL, DirectorAction, DirectorBenchReport, DiscourseDirector,
    DiscourseDirectorConfig, DiscourseDirectorMeta, DiscourseDirectorTrainConfig,
    DiscourseDirectorTrainReport, DiscourseTrajectory, DiscourseTrajectoryStep,
    ThinkMoreSketchRenderer, evaluate_discourse_director_bench, load_discourse_director_from_path,
    print_director_bench_comparison, print_director_bench_report,
    run_anchored_discourse_rollout, train_discourse_director,
};
pub use discourse_planner::{
    InterleavedTurnRealization, PlannedThoughtTrajectory, ThoughtTrajectorySummary,
    plan_and_realize_turn_reentrant_readonly, plan_thought_ir_trajectory_for_thought,
};
pub use speak_planner::{
    SpeakerSelfFacts, SpeakerSelfQuery, build_clean_abstain_intent,
    build_clean_clarification_intent, build_compare_intents, build_correction_intents,
    build_empathize_intent, build_greet_intent, build_meta_dialogue_recap_intent,
    build_share_affect_intent, clean_exact_lang_label, detect_affect_query, detect_compare_query,
    detect_followup_request, detect_greeting_clause, detect_meta_dialogue_recap,
    detect_personal_statement, detect_speaker_self_query, enforce_non_empty_speak_intent,
    extract_clean_gap_entity, extract_speaker_self_facts, next_novel_fact_for_subject,
};
pub use embodied::{
    ActiveInferenceMotorController, AgentBody, EmbodiedGoal, EmbodiedObservation,
    ExplorationPolicyMode, LearningProgressConfig, LearningProgressExplorer,
    LearningProgressMetrics, MotorDecision, MotorPrimitive, ObjectPattern,
    SensorimotorForwardModel, SimWorld2D, WorldConfig, WorldObject,
    WorldStepOutcome, extract_hemifield_embeddings,
};
pub use encoder_alignment::{
    AlignedEncoderBridge, AnchorPair, SdcReport, relative_representation,
    semantic_drift_compensation,
};
pub use engine::{CognitiveEngine, LatentReasoningTrace, ThoughtLearningReport};
pub use episodic_bench::{
    EpisodicBenchConfig, EpisodicBenchReport, print_episodic_bench_comparison,
    print_episodic_bench_report, run_episodic_mem_bench,
};
pub use eval_frontier::{
    DeliberationDepthAblation, FrontierBenchmarksStats, LoCoMoStats, LongMemEvalStats,
    LongMemEvalTrackStats, McqBenchStats, evaluate_locomo, evaluate_mcq_deliberation_depth_ablation,
    run_frontier_benchmarks,
};
pub use eval::{
    BabiEvalStats, BabiTaskStats, ComparativeBenchmarkRow, ContinualRetentionEvalStats,
    CoreV2HealthStats, EfficiencyEvalStats, EvalConfig, EvalReport, ExtendedCognitiveEvalStats,
    ExternalBenchmarksStats, MujocoEvalStats, MujocoTaskBenchStats, PerceptualEvalStats,
    PlanningEvalStats, PublishedDmControlBaseline, QaEvalStats, RecallHygieneStats,
    RippleRevisionEvalStats, RouterAndInnerVoiceStats,
    SchemaReasoningEvalStats, SimLexEvalStats, SugarCrepeEvalStats, WicEvalStats,
    build_comparative_leaderboard, format_comparative_leaderboard, run_cognitive_eval, spearman_rho,
};
pub use frame_learner::{
    BASE_TARGET_COUNT, FrameTrainReport, LanguageFrameModel, SyntacticFrameLearner,
    TARGET_CATEGORIES, apply_superordinate_concreteness_veto, extract_frame_features,
    has_perceptual_hyponym_descendants,
};
pub use generator::{generate_conceptual_response, generate_conceptual_response_with_grammar};
pub use grammar_rules::{
    BeliefRevisionTask, DeclarativeGrammarRule, DeepSleepGateConfig, GrammarParseBinding,
    GrammarParseResult, GrammarRuleKind, GrammarRuleStore, GrammaticalCase, PronounReferentClass,
    ThematicRole, default_grammar_rule_store,
};
pub use hardware_bridge::{
    HardwareElectricalPacket, HardwareMotorPacket, HardwareSensorPacket, UdpSensorMotorBridge,
    encode_sensor_packet, motor_packet_from_decision, rgb_frame_from_packet,
    sensor_packet_from_observation,
};
pub use imagination_renderer::{
    DEFAULT_FLOW_STEPS, DEFAULT_ROLLOUT_NOISE_RHO, DEFAULT_VISUAL_DETAIL_CAPACITY,
    DEFAULT_VISUAL_DETAIL_MIN_NOVELTY_COS, DEFAULT_VISUAL_DETAIL_TTL_EPOCHS,
    DYNAMIC_MASK_THRESHOLD, DynamicStaticMetrics, IMAGINATION_SPATIAL_CHANNELS,
    IMAGINATION_SPATIAL_SIZE, ImaginationCondArm, ImaginationRenderer, ImaginationRoutedDecoder,
    M66BenchArmReport, M66BenchReport, M92BenchArmReport, M92BenchReport, M94BenchArmReport,
    M94BenchReport, MOTION_LORA_CKPT_BASENAME, MOTION_LORA_EXPERTS, MOTION_LORA_MAX_BYTES,
    MOTION_LORA_RANK, MotionRegimeLoraBank, RefGuidedImaginationRenderer, TrivialMeanRenderer,
    TrivialNearestNeighborRenderer, VisualDetailBank, VisualDetailBankStats, VisualDetailEntry,
    VisualRefEncoder, compute_dynamic_static_metrics, compute_psnr_db, compute_ssim,
    correlated_randn_step, sample_logit_normal_timesteps,
};
pub use inner_voice::{
    InnerVoiceConfig, InnerVoiceInputPipeline, InnerVoiceLoop, InnerVoiceOutputPipeline,
    InnerVoiceStats, InnerVoiceUtterance, SurfaceLexicon,
};
pub use input_pipeline::{
    AudioInputPipeline, InputPipeline, PerceptualFrameOutcome, SensorInputPipeline,
    TextInputPipeline, TimeInputPipeline, TimeObservation, VisionInputPipeline,
    default_match_threshold, process_perceptual_frame, process_perceptual_frame_with_vram,
    project_numeric_bands,
};
pub use jepa1::{
    CpuMlp3, DaggerRecoveryRecord, HiroSegment, Jepa1Handle, Jepa1Runtime, Jepa1Scratch,
    Jepa1SleepBuffer, Jepa1SleepCompiler, Jepa1SleepDistillReport, Jepa1Transition,
    Jepa1WorkerState, MosaicExpertBank, MosaicMicroExpert, TemporalEnsembleBuffer,
    encode_features_to_latent, encode_obs_to_latent,
};
pub use jepa_geom::{
    DistractorOverlaySpec, JepaGeomBenchReport, M59TrainConfig, M59TrainReport, PushBlockSim,
    STASIS_GATE_CKPT_BASENAME, StasisGateModule, UMazeSim, apply_distractor_and_exogenous_overlay,
    compute_episode_kurtosis_weights, fit_ridge_probe_r2, print_jepa_geom_comparison,
    print_jepa_geom_report, run_jepa_geom_bench, train_m59_causal_geometric,
    weighted_k_branch_wta_loss,
};
pub use model::{
    CoreV3RecurrentCore, HostProgressHeadCache, RecurrentSlotBlock, WorkspaceConfig,
    WorkspaceError, WorkspaceModel, WorkspaceProfile, WorkspaceStepOutput, load_workspace_auto,
    quasimetric_from_coords, train_jepa_steps,
};
pub use vision_dual_tower::{
    ConvNeXtPicoTower, DUAL_TOWER_PATCH_TOKENS, DUAL_TOWER_SPATIAL_CHANNELS,
    DUAL_TOWER_SPATIAL_GRID, DualTowerEpochReport, DualTowerForward, DualTowerFusionHead,
    DualTowerSigLipConfig, DualTowerSigLipSample, IJepaEpochReport, IJepaPredictor,
    IJepaSpatialTower, IJepaTrainConfig, VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerConfig,
    VisionDualTowerEncoder, VisionDualTowerMeta, build_2d_grid_coords_xy, build_2d_rope_cos_sin, build_2d_sincos_pos_emb,
    collect_unlabeled_rgb_u8, compute_cross_decorrelation_loss, compute_ijepa_loss,
    compute_siglip_loss, evaluate_dual_tower_val, evaluate_dual_tower_val_hw,
    generate_simworld_rgb_frames_u8, merge_vision_dual_tower, sample_ijepa_block_masks,
    sample_ijepa_block_masks_hw, stable_softplus, train_dual_tower_siglip,
    train_ijepa_spatial_ssl, train_ijepa_spatial_ssl_with_paths,
};
pub use neural_encoders::{
    AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES, AudioClassSample, AudioEvalReport, PermissiveVisionCorpus, PermissiveVisionDataset,
    CoAlignBatching, CoAlignConfig, CoAlignEpochReport, CoAlignReport, CocoImageRecord, CocoValDataset,
    EncoderEpochReport, EncoderTrainConfig, Esc50ClipRecord, Esc50Dataset,
    FlickrImageRecord, MultiCropVisionOutcome, NeuralAudioEncoder, NeuralPerceptualEncoders,
    NeuralVisionEncoder,
    SpeechCommandRecord, SpeechCommandsDataset, SPATIAL_TEMPORAL_BLOCKS, SPATIAL_TEMPORAL_CHANNELS,
    SPATIAL_TEMPORAL_FF_DIM, SPATIAL_TEMPORAL_HEADS, SPATIAL_TEMPORAL_PATCHES,
    SpatialTemporalPredictor, TEMPORAL_VISION_ACTION_DIM, spatial_map_to_patches,
    VIDEO_CLIP_FRAMES, VISION_INPUT_SIZE, VisionEvalReport, VisionTextPair, VisionTextPairU8,
    VisualGenomeDataset, build_coalign_batch_schedule, coalign_multimodal_encoders,
    coalign_multimodal_encoders_m28,
    compute_coco_val_dhashes, compute_rgb_dhash, evaluate_audio_encoder, evaluate_audio_subset,
    evaluate_vision_encoder, rgb_frame_to_chw, rgb_frame_to_chw_64,
    rgb_frame_to_u8_hwc, rgb_u8_hwc_to_chw, synthesize_negclip_caption, train_audio_encoder,
    train_audio_encoder_joint, load_fsd50k_mel_clips, pretrain_audio_encoder_fsd50k_ssl, train_vision_encoder, train_vision_encoder_u8,
    waveform_to_log_mel_40x64,
};
pub use neurogenesis::{
    DynamicRimCellModule, DynamicRimPool, DynamicRimSpecialist, DynamicSpecialistSummary,
    NeurogenesisConfig,
};
pub use output_pipeline::{
    AgentBridgeCommandDecoder, ChannelOutputSubscriber, DecoderRegistrationInfo, DecoderRegistry,
    DecoderRegistryStats, EegInspectorOutputPipeline, EegOutputSubscriber, LanguageOutputConfig,
    LanguageOutputPipeline, MotorActuatorOutputPipeline, MotorOutputConfig, OutputPipeline,
    OutputSubscriber, RoutedDecoder, build_eeg_packet,
};
pub use output_router::{
    HostOutputRouterCache, OutputRouterConfig, OutputRouterModule, RouterCounterfactualReport,
    RouterEpochReport, RouterEvalReport, RouterSample, RouterTrainConfig, RoutingDecision,
    build_router_training_dataset, channel_semantic_prototype, evaluate_output_router,
    evaluate_router_counterfactual, train_output_router,
};
pub use perceptual::{
    AudioBuffer, AudioChannelLayout, AudioRawInput, AudioSpectrogramPipeline, FrameDiffGrid,
    LetterboxMapping, PERCEPTUAL_AUDIO_FEAT_DIM, PERCEPTUAL_SENSOR_FEAT_DIM,
    PERCEPTUAL_VISION_FEAT_DIM, PixelRect, RgbImageFrame, SensorRawInput, SensorTelemetryPipeline,
    TACTILE_RAW_DIM, TactilePipeline, VisionFileOrFramePipeline, VisionRawInput,
    base_projection_matrix, crop_roi_rgb, encode_motion_delta,
    extract_audio_descriptor_from_waveform, extract_sensor_descriptor_48,
    extract_vision_descriptor_96, fuse_pose_and_motion, project_perceptual_base, read_telemetry_csv,
    read_wav_audio, read_wav_mono, resize_letterbox_area_rgb, write_wav_pcm16,
    write_wav_stereo_pcm16,
};
pub use perceptual_adapter::{
    ADAPTER_HIDDEN_DIM, EmaAdapterShadow, HostAdapterCache, ModalAdapterModule,
    PerceptualAdapterBank,
};
pub use planner::{
    HorizonPlan, PlannerConfig, StallBreaker, StallStatus, SubGoalCandidate, SubGoalSource,
    plan_motor_horizon, plan_motor_horizon_with_affect, propose_graph_subgoals,
};
pub use plasticity::{
    NeuralPlasticityStats, OnlineMicroAdaptReport, SleepPlasticityConfig, SleepPlasticityEngine,
};
pub use policy::{
    ActiveInferencePolicy, NUM_POLICY_ACTIONS, POLICY_CUE_DIM, PolicyConfig, PolicyCueFeatures,
    PolicyEpochReport, PolicyEpisodeSample, PolicyTrainConfig, build_policy_training_dataset,
    evaluate_active_inference_policy, ranked_policy_probs, train_active_inference_policy,
};
pub use qa::{
    MemoryQaResult, MemoryQueryKind, parse_memory_query, try_answer_memory_query,
    try_answer_memory_query_at, try_answer_memory_query_with_grammar,
};
pub use daemon::{
    DaemonConfig, DaemonMetricSample, DaemonStatus, DaemonStopSummary, NeuroaxisDaemon,
    ShadowShardSummary, StudyJobKind, StudyJobSpec, StudyQueueState,
    merge_shadow_summary_in_sleep, read_metrics_history, select_affective_study_job_index,
    shadow_read_text_shards, shadow_read_text_shards_with_grammar, spawn_async_inner_voice_worker,
    study_jobs_from_curriculum,
};
pub use discourse::{
    DiscourseMemory, DiscourseNormalized, TechnicalCue, TypedRelationInduction,
    normalize_discourse_text, normalize_utterance_for_engine, segment_clauses,
    segment_clauses_with_grammar, try_induce_typed_relations,
};
pub use ipc::{IpcClient, IpcEvent, IpcRequest, IpcResponse, IpcServer, IpcSubscription};
pub use l3_immersion::{
    L3GrammarInductionReport, L3ImmersionConfig, L3ImmersionReport, SituatedQaExample,
    SituatedRoleExample, UnsupervisedL3Immersion, load_permissive_audio_vectors,
    load_permissive_vision_vectors, load_wiki_jsonl_all, load_wiki_jsonl_split,
};
pub use l3_immersion_bench::{
    L3LangBenchMetrics, M65BenchReport, SentenceOrder, print_m65_bench_comparison,
    print_m65_bench_report, reorder_sentences, run_m65_l3_immersion_bench,
    run_m65_l3_immersion_bench_with_order,
};
pub use language_learner::{
    CslsAlignmentReport, DiscoveredSuffix, LanguageSelfLearner, MdlSuffix, PivotObservationReport,
    VecMapAlignmentReport, build_ppmi_embeddings, build_smoothed_ppmi_embeddings, csls_score,
};
pub use mcp::NeuroaxisMcpProxy;
pub use plausibility_train::{
    PlausibilityTrainConfig, PlausibilityTrainReport, train_plausibility_scorer,
};
pub use reasoning::{
    AbstractReasoner, ActionRole, ActiveInferenceToolSelector, AgentCommandRequest,
    AgentCommandResult, AnalogyResult, AutonomousGapResolution, CognitiveGoal, CommandPolicy,
    ConceptAbstraction, CounterfactualResult, EpisodicWorldState, GoalKind, GoalStatus,
    HypothesisVerdict, ReasoningChain, ReasoningStep, RelationalSchemaKind, RelationalSchemaRule,
    S2GoalStack, SandboxedCommandExecutor, SchemaPrediction, classify_episode_action_role,
    resolve_episodic_entity_location, trace_episodic_world_state,
};
pub use retention_gate::{
    MemoryAnchorSnapshot, RetentionDomain, SleepRetentionConfig, SleepRetentionGate,
    SleepRetentionReport,
};
pub use speech_decoder::{
    DecodedSpeechPlan, DiscourseIntent, HostSpeechDecoderCache, NUM_CLAUSE_SLOTS,
    NUM_DISCOURSE_INTENTS, NUM_STYLE_VARIANTS, SPEECH_CUE_DIM, SpeechCueFeatures,
    SpeechDecoderConfig, SpeechDecoderModule, SpeechEpochReport, SpeechEvalReport, SpeechSample,
    SpeechTrainConfig, build_speech_training_dataset, compose_curiosity_question,
    decode_thought_to_speech, decode_thought_to_speech_with_relations,
    decode_thought_to_speech_with_relations_and_grammar, evaluate_speech_decoder,
    extract_speech_cues, train_speech_decoder,
};
pub use system1::{
    CompiledS1Skill, MetacognitiveArbitrator, S1_HIDDEN_DIM, S1_NUM_PRIMITIVES, S1SkillBank,
    S2Demonstration, S2DemonstrationBuffer, S2ToS1Compiler, SafetyConfig, SafetyLayer,
    SkillCompileReport, System1Handle, System1Runtime, primitive_idx_to_motor_kind,
};
pub use sense_head_train::{
    SENSE_HEAD_CKPT, SenseHeadTrainConfig, SenseHeadTrainReport, train_sense_head,
};
pub use text_multiview::{ByteTrigramIndex, TextZoom, rrf_rank};
pub use text_planes::{
    DEFAULT_TEXT_DETAIL_CAPACITY, PendingClarification, TextDetailBank, TextDetailEntry,
    TextFocusOutput, TextFocusTrigger, TextTokenFocus, VerbatimSpan, VerbatimSpanKind,
    detect_verbatim_query_kind, extract_verbatim_spans, maybe_run_text_focus,
    try_parse_clarification_reply,
};
pub use text_train::{
    ContextualTextTrainConfig, ContextualTextTrainReport, LongContextTextTrainConfig,
    LongContextTextTrainReport, build_clean_sense_profile, build_word_embedding_lookup,
    build_word_pos_map, calibrate_contextual_text_encoder, score_wic_pair_components,
    synthesize_negclip_5way_m41, train_contextual_text_encoder,
    train_contextual_text_long_context,
};
pub use code_sandbox::{
    CodeLang, CodeRealizerPipeline, CodeRealizerStats, CodeSynthesisOutcome, SandboxedCodeVerifier,
    SandboxedVerifyResult, validate_scoped_syntax_with_spec,
};
pub use dedicated_realizer::{
    SharedDedicatedRealizer, default_realizer_bpe_for_ckpt, default_realizer_paths,
};
pub use neuroaxis_grounding::{CodeLangRegistry, CodeLangSpec, ToolchainSpec};
pub use thought_realizer::{
    FtpoFailureExample, MouthCycleMonitor, MouthCycleMonitorReport, MouthMonitorReason,
    MouthMonitorStats, VerifiedReplyMeta, locate_ftpo_fail_pos,
};
pub use runtime::{
    CognitiveRuntime, ConceptInspection, RuntimeCommand, RuntimeConfig, RuntimeEngineSnapshot,
    RuntimeHandle, RuntimeLoopStats,
};
pub use rim::{
    NUM_SPECIALISTS, RIM_CUE_DIM, RIM_GATE_DIM, RimConfig, RimCounterfactualReport,
    RimCueFeatures, RimEpochReport, RimSpecialistBank, RimStepOutput, RimTrainConfig,
    RimTrainingEpisode, RimWriteAblationRow, build_rim_training_episodes,
    evaluate_rim_counterfactual, evaluate_rim_specialists, neutral_rim_cue,
    rim_routing_slot_bias_tensor, rim_routing_slot_bias_with_mat, rim_slot_gate_matrix,
    run_d003_rim_write_ablation, train_rim_specialists,
};
pub use robotics_train::{
    RoboticsTrainConfig, RoboticsTrainReport, evaluate_robotics_models_ab,
    train_robotics_world_model,
};
pub use abstraction_bench::{
    AbstractionBenchConfig, AbstractionBenchReport, ArmMetrics, CborPersistenceProbeReport,
    NoiseProbeReport, ThoughtIrUnfoldingProbeReport, TierMetrics,
    print_abstraction_bench_comparison, print_abstraction_bench_report, run_abstraction_bench,
};
pub use scientist::{
    CausalExperimentOutcome, CausalLabEnv, PrimitiveOp, SymbolicPlanOutcome, plan_symbolic_task,
    rehearse_skill_in_imagination, run_active_causal_experiment,
};
pub use scientist_bench::{
    ScientistBenchConfig, ScientistBenchReport, print_scientist_bench_comparison,
    print_scientist_bench_report, run_scientist_bench,
};
pub use session::{
    IncrementalSaveReport, SessionNeuralLoadReport, SessionPaths, build_configured_engine_from_dir,
    load_dynamic_rims_into_engine, load_live_session, load_session_grammar_and_learner,
    load_session_neural_state_into_engine, save_incremental_session, save_live_session,
};
pub use soak::{SoakConfig, SoakReport, read_process_rss_mib, run_soak_campaign};
pub use sound_imagination::{
    SOUND_IMAG_CHUNK_PCM_SAMPLES, SOUND_IMAG_DEFAULT_STEPS, SOUND_IMAG_DETAIL_DIM,
    SOUND_IMAG_MEL_FRAMES, SOUND_IMAG_NOISE_STD, SOUND_IMAG_OVERLAP_PCM_SAMPLES,
    SOUND_IMAG_PREFIX_FRAMES, SOUND_IMAG_SLOTS, SeamMetrics, SoundImaginationConfig,
    SoundImaginationMeta, SoundImaginationRenderer, SoundImaginationRoutedDecoder,
    SoundImaginationSequence, compute_seam_metrics, crossfade_mel_chunks, crossfade_pcm_chunks,
    normalize_slots_flat, pcm_16k_to_detail_patch, pcm_16k_to_sound_vocos_mel,
    pcm_16k_to_vocos_mel, select_active_pcm_window, slots_from_summary, vocode_mel_to_pcm,
    vocode_mel_to_pcm_gl16, z_normalize_vec,
};
pub use specialists::{
    CausalTemporalSpecialist, InductionPrediction, MultimodalLanguageSpecialist, ResolvedUtterance,
    SpatialVisualSpecialist, SurpriseDetectorSpecialist, SyntacticLocationSpecialist,
    SyntacticRelationalSpecialist, UtteranceAnalysis, ZeroShotBenchmarkReport, ZeroShotTestCase,
    evaluate_zero_shot_generalization, evaluate_zero_shot_with_learner,
    zero_shot_unseen_test_frames,
};
pub use thought_bench::{ThoughtBenchReport, run_thought_bench};
pub use tom::{
    BtomInference, TomQueryAnswer, ensure_epistemic_concept, infer_agent_belief_from_trajectory,
    ingest_epistemic_sentence, try_answer_tom_query,
};
pub use tom_bench::{
    TomBenchConfig, TomBenchReport, print_tom_bench_comparison, print_tom_bench_report,
    run_tom_bench,
};
pub use vision_bind::{
    AdaptiveGlimpseConfig, AdaptiveGlimpseOutcome, CANVAS_CELLS, CANVAS_DIM, CANVAS_GRID,
    FOVEA_NUM_TOKENS, FOVEA_PATCH_DIM, FOVEA_PATCH_PX, FixationPrior, FoveatedGlimpse,
    FoveatedPatchEncoder,
    FoveatedTokenizer, M60TrainConfig, M60TrainReport, MotionGatedCanvas, SMALL_OBJ_CLASSES,
    SPATIAL_FEAT_DIM, SR_ROPE_HALF_DIM, VISION_BIND_CKPT_BASENAME, VISION_NUM_SLOTS,
    VisionBindBenchReport, VisionBindMeta, VisionBindModule, VisualSlotBinder, VisualSlotOutput,
    apply_sr_rope_3d,
    build_sr_rope_cos_sin, print_vision_bind_comparison, print_vision_bind_report,
    run_vision_bind_bench, run_vision_bind_bench_with_ckpt_dir, split_caption_compositional,
    train_m60_vision_bind,
};
pub use vram_memory::VramMemoryIndex;
pub use voice_synth::{
    AudioSpeechDecoder, FormantVoiceSynthesizer, SynthesizedSpeech, VOICE_SAMPLE_RATE,
    VoiceProsodyConfig, VoiceSynthesisRequest, discourse_intent_from_thought, play_wav_nonblocking,
};
pub use web_cockpit::{
    AudioSpatialTelemetry, COCKPIT_HTML, CockpitGraphEdge, CockpitGraphNode, CockpitSnapshot,
    ParsedHttpRequest, ResourceMemoryTelemetry, ThinkingFlowEvent, WebCockpitConfig,
    WebCockpitHandle, format_sse_frame, parse_http_request, percent_decode,
    thinking_flow_event_from_eeg,
};
pub use camera::{
    CAMERA_DEFAULT_SIZE, CAMERA_THUMB_SIZE, CameraPose, CameraTelemetrySnapshot, LiveCameraSource,
    PoseQueriedCanvas, SyntheticPoseCamera, apply_merope_pose_embedding, apply_merope_pose_inverse,
    encode_base64_standard, encode_rgb_frame_png_base64,
};
pub use m64_bench::{M64BenchReport, print_m64_bench_report, run_m64_bench};
pub use multimodal_monitor::{
    AudioMonitorEncoder, MentalSketchConfig, MentalSketchOutcome, MentalSketchStats,
    MentalSketchpad, MultimodalCandidateScore, MultimodalMonitorConfig, MultimodalMonitorDecision,
    MultimodalSelfMonitor, SketchModality, VisualMonitorEncoder,
};
pub use neural_voice::{
    ConsentedSynthesisOutcome, ExpressiveVoiceCfmModel, ExpressiveVoiceTrainConfig,
    ExpressiveVoiceTrainReport, NeuralVoiceSynthesizer, NeuralVoiceTrainConfig,
    NeuralVoiceTrainReport, SPEAKER_VOICE_EMBED_DIM, SpeakerVoiceCfmModel, SpeakerVoiceTrainConfig,
    SpeakerVoiceTrainReport, VOICE_EXPRESSIVE_MAX_MEL_FRAMES, VoiceCfmConfig, VoiceCfmModel,
    VoiceExpressiveBenchReport, VoiceImitationPolicyError, VoiceSpeakerBenchReport,
    VoiceVocosConfig, VoiceVocosModel, apply_imitation_watermark,
    build_sound_mel_filterbank_40x257, compute_monotonic_char_durations,
    compute_voice_acoustic_metrics, extract_frame_prosody_targets,
    extract_indep_log_mel_stats_80d, fast_griffin_lim_16khz, istft_16khz,
    length_regulate_indices, mel_to_mag_richardson_lucy_16khz,
    print_voice_expressive_bench_report, print_voice_speaker_bench_report,
    run_voice_expressive_bench, run_voice_speaker_bench, stft_features_16khz,
    stft_sound_features_16khz, train_expressive_neural_voice, train_neural_voice,
    train_speaker_neural_voice, vocode_sound_mel_gl16,
};
pub use speech_stream::{
    M64_SPEECH_HOLDOUT_PHRASES, SpeechStreamTrainConfig, SpeechStreamTrainReport,
    StreamingSpeechConfig, StreamingSpeechEmission, StreamingSpeechEncoder, StreamingSpeechSession,
    char_error_rate, ctc_greedy_decode, ctc_loss_and_grad_single, encode_speech_chars,
    load_speechcmd_split_files, train_streaming_speech_encoder, waveform_to_log_mel_varlen,
};
pub use world_model::{
    JepaDiagnostics, JepaTrainConfig, PersistenceProbe, WorldEpisode, WorldModelEpochReport,
    build_core_v3_episodes, build_narrative_episodes, compute_correlated_sigreg_loss,
    compute_mixture_variogram_energy_score_loss, compute_sigreg_loss, compute_slot_diversity_loss,
    compute_slot_gram_variogram, compute_subspace_sigreg_loss, evaluate_multitopic_slot_retention,
    evaluate_persistence_probe, evaluate_world_model, train_jepa_bptt,
};
