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
