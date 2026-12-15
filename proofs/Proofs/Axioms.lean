/-
# Axiom audit

Every headline theorem of the development is printed with its axiom dependencies.  The expected
output for each is a subset of

    'PECT.<name>' depends on axioms: [propext, Classical.choice, Quot.sound]

which is the standard classical kernel triple (a few theorems need only `propext`, one needs
none).  Any occurrence of `sorryAx` in this list means a proof is incomplete, so this file is the
guard against silent `sorry`s.
-/
import Proofs

#print axioms PECT.obs_specimen_diff_close
#print axioms PECT.factorial_mean_decomp
#print axioms PECT.mean_interaction_le
#print axioms PECT.Pipeline.run_separation_requires_tokenizer
#print axioms PECT.Pipeline.encode_separation_requires_tokenizer
#print axioms PECT.augTok_ne_of_anchor_ne
#print axioms PECT.augTok_ne_imp
#print axioms PECT.blind_domain_characterization
#print axioms PECT.conditioned_solution_set_not_identified
#print axioms PECT.zToken_determines_waveform
#print axioms PECT.zero_curvature_never_learns
#print axioms PECT.jepaRisk_prediction_ceiling_ctx
#print axioms PECT.jepaRisk_prediction_ceiling_info
#print axioms PECT.jepaRisk_eq_zero_iff
#print axioms PECT.zscore_eq_of_affine
#print axioms PECT.affine_of_zscore_eq
#print axioms PECT.deltaGlobal_dependsOnly
#print axioms PECT.deltaLocal_dependsOnly_univ
#print axioms PECT.cornerSet_card
#print axioms PECT.zToken_separates_affine_class
#print axioms PECT.affine_latent_linearly_decodable
#print axioms PECT.decodable_separates
#print axioms PECT.pair_diff_condition_close
#print axioms PECT.summary_anchors_do_not_determine
#print axioms PECT.conditioned_zero_not_decodable
#print axioms PECT.wdOnly_iterate
#print axioms PECT.rectangle_composition_close
#print axioms PECT.cross_specimen_floor
#print axioms PECT.bgResidual_additive_invariant
#print axioms PECT.ratioFeat_scale_invariant
#print axioms PECT.relative_anchor_affine_invariant
#print axioms PECT.anchor_pair_asymmetry
#print axioms PECT.rectangle_residual_eq
#print axioms PECT.rectLoss_eq_zero_iff_additive
#print axioms PECT.rectangle_zero_predicts_unseen_combo
#print axioms PECT.pairwise_rectangle_closure_additive
#print axioms PECT.cell_diff_close
#print axioms PECT.specimen_changing_floor
#print axioms PECT.rectSum_eq_zero_iff
#print axioms PECT.rectSum_eq_zero_of_additive2
#print axioms PECT.rectLoss4_eq_zero_iff_additive
#print axioms PECT.unifiedRisk_nonneg
#print axioms PECT.unifiedRisk_eq_zero_iff
#print axioms PECT.allowedPair_count
#print axioms PECT.specimenAnchoredPair_count
#print axioms PECT.conditionAnchoredPair_count
#print axioms PECT.allowedPair_specimenChanging_count
#print axioms PECT.samplesPerScan_eq
#print axioms PECT.exists_pixel_outside_defect
#print axioms PECT.no_condition_only_gt
#print axioms PECT.four_scans_share_target

#print axioms PECT.affine_image_max
#print axioms PECT.normalisation_dichotomy
#print axioms PECT.per_scan_divisor_loses_amplitude
#print axioms PECT.minmax_affine
#print axioms PECT.minmax_loses_amplitude
#print axioms PECT.minmax_nonlocal
#print axioms PECT.peakOn_scale
#print axioms PECT.peakEarly_decomp
#print axioms PECT.liftoff_amplitude_not_identifiable
#print axioms PECT.gain_identifiable_on_background
#print axioms PECT.ptp_perm
#print axioms PECT.ptp_not_injective

#print axioms PECT.lattice_misses_cell_centre
#print axioms PECT.starPitch_is_15_radii
#print axioms PECT.star_blind
#print axioms PECT.extent_exceeds_token
#print axioms PECT.token3d_smaller_than_defect
#print axioms PECT.token3d_never_contains_defect
#print axioms PECT.pooling_not_injective
#print axioms PECT.obsAt_independent_of_defect
#print axioms PECT.pixel_decoder_blind
#print axioms PECT.blind_fraction

#print axioms PECT.sum_sub_mean
#print axioms PECT.inner_decomp
#print axioms PECT.risk_decomp
#print axioms PECT.minimiser_is_condition_only
#print axioms PECT.latent_cannot_decode
#print axioms PECT.resid_condition_invariant
#print axioms PECT.resid_sufficient
#print axioms PECT.variance_floor_forces_nuisance
#print axioms PECT.variance_floor_leak_quantity
#print axioms PECT.mask_off_defect_no_gradient

#print axioms PECT.pixel_metric_disagrees_with_detection
#print axioms PECT.per_scan_vs_per_pixel
#print axioms PECT.na_fill_zero_inverts
#print axioms PECT.sizing_readout_blind

#print axioms PECT.temporal1d_fails
#print axioms PECT.spatio5x5_fails
#print axioms PECT.spazio3d_fails
#print axioms PECT.spazio3d_geometry_ok
#print axioms PECT.crossCondition_passes
#print axioms PECT.only_cross_condition_admissible

#print axioms PECT.condDist_eq_zero_iff
#print axioms PECT.train_test_disjoint
#print axioms PECT.train_union_test
#print axioms PECT.card_protocolTrainPool
#print axioms PECT.protocol_test_forces_unseen
#print axioms PECT.pair_strata_partition
#print axioms PECT.pairStratum_disjoint
#print axioms PECT.mixedDiff12_eq_zero_of_additive
#print axioms PECT.thirdDiff_eq_zero_of_additive
#print axioms PECT.exists_thirdDiff_ne_zero
#print axioms PECT.stageTargets_mono
#print axioms PECT.stageTargets_three
#print axioms PECT.directedPairs_eq_stagePairs_three

#print axioms PECT.riskBlind_decomp
#print axioms PECT.blind_minimiser_eq
#print axioms PECT.blind_output_separates_specimens
#print axioms PECT.sum_sq_sub_mean_pos
#print axioms PECT.blind_risk_pos
#print axioms PECT.conditioned_zero_risk
#print axioms PECT.conditioned_optimum_does_not_imply_invariance
#print axioms PECT.riskBlindOn_decomp
#print axioms PECT.blindOn_minimiser_eq
#print axioms PECT.blindOn_minimiser_drift

#print axioms PECT.zscore_affine
#print axioms PECT.zscore_amplitude_lost
#print axioms PECT.recover_of_zscore
#print axioms PECT.centered_add_group_const
#print axioms PECT.centered_idempotent
#print axioms PECT.centered_group_const_eq_zero
#print axioms PECT.centerDiff_uniform_sound
#print axioms PECT.centerDiff_add_defect
#print axioms PECT.obs_diff_condition_only
#print axioms PECT.restrictIdx_independent_outside

#print axioms PECT.gd_error_iterate
#print axioms PECT.gd_error_contraction
#print axioms PECT.component_error_ordering
#print axioms PECT.component_steps_to_epsilon

#print axioms PECT.alignByPeak_neg
#print axioms PECT.patchSign_neg
#print axioms PECT.alignPatchByCenter_neg
#print axioms PECT.batchCenter_of_large
#print axioms PECT.batchCenter_of_small
#print axioms PECT.batchCenter_add_group_const_large
#print axioms PECT.le_popStd_iff
#print axioms PECT.reluR_lipschitz
#print axioms PECT.hinge_antitone

#print axioms PECT.emaRun_const
#print axioms PECT.momRun_closed
#print axioms PECT.momRun_zero_mu
#print axioms PECT.momentumStep_zero_mu
#print axioms PECT.adam_v_nonneg
#print axioms PECT.adam_denom_pos
#print axioms PECT.adamStep_zero_beta
#print axioms PECT.adamStep_zero_beta_bound

#print axioms PECT.normalizedL1_affine
#print axioms PECT.sigregFinite_nonneg
#print axioms PECT.sigregFinite_eq_zero_iff

#print axioms PECT.gradAbs_circShift
#print axioms PECT.alignToPeak_peak_at
#print axioms PECT.sum_alignToPeak

#print axioms PECT.centerDiffField_affine_eq_zero
#print axioms PECT.centerDiffField_affine_add_center_defect
#print axioms PECT.cross_specimen_contrast_alignment
#print axioms PECT.cross_specimen_alignment_iff
#print axioms PECT.temporal_center_cannot_distinguish
#print axioms PECT.defectField_context_eq_iff
#print axioms PECT.spatial_mask_lower_bound
#print axioms PECT.temporal_window_identifies
#print axioms PECT.centerDiffField_add_const
#print axioms PECT.ringMean_add_const
#print axioms PECT.linear_resample_kernel_nontrivial
#print axioms PECT.decimateEven_not_injective
#print axioms PECT.decimateEven_injective_on_even_support
#print axioms PECT.pipelineNorm_affine
#print axioms PECT.linear_stage_composition_kernel_nontrivial
#print axioms PECT.specimen_transfer_nonidentifiable
#print axioms PECT.specimen_transfer_unprovable_of_finite_support
#print axioms PECT.dftZ_circShift
#print axioms PECT.norm_dftZ_circShift

#print axioms PECT.pair_attribution_impossible
#print axioms PECT.factorial_mean_specimen
#print axioms PECT.factorial_specimen_diff
#print axioms PECT.linear_readout_affine_invariant_iff
#print axioms PECT.ringMean_weights_not_invariant
#print axioms PECT.centerDiff_weights_satisfy
#print axioms PECT.normalizeByPeak_scale
#print axioms PECT.peak_normalize_recover
#print axioms PECT.peak_normalize_injective
#print axioms PECT.logSlope_gain_invariant

/-! ## Complete audit: every remaining theorem of the development -/
#print axioms PECT.popMean_affine
#print axioms PECT.popVar_affine
#print axioms PECT.popStd_affine
#print axioms PECT.scanFiber_card_pos
#print axioms PECT.fiberMean_centered
#print axioms PECT.obs_diff_specimen_only
#print axioms PECT.axisDist_le_one
#print axioms PECT.condDist_le_three
#print axioms PECT.condDist_pos_of_ne
#print axioms PECT.val_test_disjoint
#print axioms PECT.card_protocolTrainConds
#print axioms PECT.card_protocolTrainSpecs
#print axioms PECT.mem_directedPairs
#print axioms PECT.condDist_pos_of_pair
#print axioms PECT.mem_stageTargets
#print axioms PECT.stageTargets_zero
#print axioms PECT.stagePairs_mono
#print axioms PECT.norm_ZMod.stdAddChar
#print axioms PECT.int_half_abs
#print axioms PECT.defectDiameter_is_twice_radius
#print axioms PECT.currentPatchSpan_eq
#print axioms PECT.defectDiameterMin_is_twice_radius
#print axioms PECT.defectDiameterMax_is_twice_radius
#print axioms PECT.reference_radius_between_min_max
#print axioms PECT.centre_lattice_within
#print axioms PECT.reference_defect_contains_centre
#print axioms PECT.centre_lattice_misses_smallest
#print axioms PECT.centre_pitch_exceeds_smallest_diameter
#print axioms PECT.largest_defect_within_patch_span
#print axioms PECT.affine_image_min
#print axioms PECT.maxOf_image_affine
#print axioms PECT.minOf_image_affine
#print axioms PECT.maxOf_image_scale
#print axioms PECT.minmax_scale_blind
#print axioms PECT.peakOn_add_of_zero_on
#print axioms PECT.meanS_add_interaction
#print axioms PECT.abs_meanS_interaction_le
#print axioms PECT.riskInt_decomp
#print axioms PECT.minimiser_with_interaction
#print axioms PECT.interaction_minimiser_close
#print axioms PECT.additive_minimiser_excess_risk_le
#print axioms PECT.residInt_eq
#print axioms PECT.residInt_separated
#print axioms PECT.residInt_condition_drift_le
#print axioms PECT.variance_floor_leak_quantity_robust
#print axioms PECT.popVar_nonneg
#print axioms PECT.reluR_nonneg
#print axioms PECT.reluR_mono
#print axioms PECT.sup'_abs_close
#print axioms PECT.normalizeByPeak_close
#print axioms PECT.pipelineNorm_close
#print axioms PECT.linear_stage_composition_kernel_nontrivial'
#print axioms PECT.sum_sub_meanOn
#print axioms PECT.inner_decompOn
#print axioms PECT.currentPatchCentres_eq
#print axioms PECT.current_star_patch_profile
#print axioms PECT.cond_card
#print axioms PECT.scan_card
#print axioms PECT.specimen_card
#print axioms PECT.scans_per_specimen
#print axioms PECT.gtOf_ignores_condition
#print axioms PECT.record_seconds
#print axioms PECT.grid_card
#print axioms PECT.signalVarFrac_lt
#print axioms PECT.affine_linear_sum_eq_zero
#print axioms PECT.centerDiffField_add
#print axioms PECT.centerDiffField_center_defect
#print axioms PECT.exists_peak
#print axioms PECT.peakIdx_spec
#print axioms PECT.sum_circShift
#print axioms PECT.wedgeBank3_partition
#print axioms PECT.wedgeBank3_length

#print axioms PECT.additive_of_mixedDiff_zero
