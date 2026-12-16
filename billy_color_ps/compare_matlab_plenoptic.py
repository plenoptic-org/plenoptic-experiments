import einops
import pathlib
from collections import OrderedDict
import plenoptic as po
import scipy.io as sio
import torch

from plenoptic.models.portilla_simoncelli import LOWPASS_SHIFTS


def load_matlab_statistics(path):
    """Load a MATLAB reference without squeezing scale or channel dimensions."""
    matlab = sio.loadmat(path)
    params = matlab["params"]
    matlab["params"] = {key: torch.as_tensor(params[key][0, 0]) for key in params.dtype.names}
    for key in ["Nsc", "Nor", "Na"]:
        matlab[key] = matlab[key].item()
    matlab.pop("__header__")
    matlab.pop("__version__")
    matlab.pop("__globals__")
    return matlab


def matlab_to_plenoptic_dict(params, n_scales, n_orientations, n_channels=3):
    """
    This only renames, rearranges, and selects active blocks: correlations are
    still covariances, phase signs are unchanged, and symmetric entries remain.
    The normalization helper adds ``std_reconstructed`` and ``magnitude_std``.
    Tensor copies keep later normalization from modifying the MATLAB arrays.
    """
    for key in ["cousinMagCorr", "parentMagCorr", "parentRealCorr"]:
        # MATLAB omits trailing singleton dimension, which when n_scales is 1
        # (or 2 for parentMagCorr) leads to invalid shape. Restore those
        # singleton axes
        if params[key].ndim != 3:
            params[key] = params[key].unsqueeze(-1)

    # For some stats, axes are in different order:
    params["autoCorrMag"] = params["autoCorrMag"].permute(4, 0, 1, 3, 2)
    params["autoCorrReal"] = params["autoCorrReal"].permute(3, 0, 1, 2)
    params["pixelLPStats"] = params["pixelLPStats"].permute(1, 0)

    # stats shared with grayscale
    rep = OrderedDict()
    rep["pixel_statistics"] = params["pixelStats"]
    rep["auto_correlation_magnitude"] = params["autoCorrMag"]
    rep["skew_reconstructed"] = params["pixelLPStats"][..., : n_scales + 1]
    rep["kurtosis_reconstructed"] = params["pixelLPStats"][..., n_scales + 1 :]
    rep["auto_correlation_reconstructed"] = params["autoCorrReal"][..., :-1]
    rep["var_highpass_residual"] = params["varianceHPR"]

    # Color-only marginal statistics: pixelStats uses RGB, these use PCA bands.
    rep["color_covariance"] = params["colorCorr"]
    rep["auto_correlation_transformed"] = params["autoCorrReal"][..., -1]

    # pixelStatsPCA has two additional columns, PCA min and max, which are not
    # constrained by MATLAB synthesis (and not computed in plenoptic), so we
    # drop them
    rep["skew_transformed"] = params["pixelStatsPCA"][:, 0]
    rep["kurtosis_transformed"] = params["pixelStatsPCA"][:, 1]

    # Color magnitude matrices already combine channel and orientation. Unlike
    # grayscale MATLAB output, the color MATLAB output has no extra placeholder scale
    # to discard for these statistics.
    rep["cross_orientation_correlation_magnitude"] = params["cousinMagCorr"]
    rep["cross_scale_correlation_magnitude"] = params["parentMagCorr"]
    rep["cross_scale_correlation_real"] = params["parentRealCorr"][..., :-1]

    n_lowpass_signals = len(LOWPASS_SHIFTS) * n_channels
    n_signals = n_channels * n_orientations
    # Retain real correlations, which the grayscale conversion discards. The
    # final cousin/parent planes instead describe the shifted lowpass signals.
    cor = params["cousinRealCorr"][:n_signals, :n_signals, :-1]
    rep["cross_orientation_correlation_real"] = cor

    # Correlations withthe shifted lowpass image.
    lowpass_cor = params["cousinRealCorr"][:n_lowpass_signals, :n_lowpass_signals, -1]
    rep["cross_correlation_lowpass"] = lowpass_cor
    lowpass_coarsest = params["parentRealCorr"][:, :n_lowpass_signals, -1]
    rep["cross_correlation_coarsest_scale_lowpass"] = lowpass_coarsest

    # There are lots of placeholder zeros, just checking that we're doing the
    # above correct
    assert (params["cousinRealCorr"][n_signals:, n_signals:, :-1] == 0).all()
    assert (params["cousinRealCorr"][n_lowpass_signals:, n_lowpass_signals:, -1] == 0).all()
    assert (params["parentRealCorr"][:, n_lowpass_signals:, -1] == 0).all()

    for k, v in rep.items():
        # add batch dimension
        rep[k] = v.unsqueeze(0)

    return rep


def construct_normalizing_dict(
    plen_ps: po.models.PortillaSimoncelli,
    img: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Construct dictionary to normalize covariances in PS representation.

    The matlab code computes covariances instead of correlations for the
    cross-orientation and cross-scale correlations. Here, we construct the
    tensors required to normalize those covariances to correlations, which are
    the square root of the outer product of the variances of the tensors that
    created them (intermediaries not present in the final PS model output).

    This extends the helper in plenoptic/tests/test_models.py. Grayscale calls
    use the original two arguments. For color, img must already be transformed
    into the PCA basis. Channel and orientation are combined before the same
    einsum calculations. All variances come from the image's pyramid coefficients,
    including the expanded lowpass used by the additional color statistics.

    """
    _, coeffs, _, lowpass = plen_ps._compute_pyr_coeffs(img)
    mags, reals = plen_ps._compute_intermediate_representations(coeffs)
    doub_mags, doub_sep = plen_ps._double_phase_pyr_coeffs(coeffs)

    mags_var = torch.stack([m.var((-2, -1), correction=0) for m in mags], -1)
    reals_var = torch.stack([r.var((-2, -1), correction=0) for r in reals], -1)

    if plen_ps.color_statistics:
        mags_var = einops.rearrange(mags_var, "b c o s -> b 1 (c o) s")
        reals_var = einops.rearrange(reals_var, "b c o s -> b 1 (c o) s")

    normalizing_dict = {}
    com = einops.einsum(mags_var, mags_var, "b c o1 s, b c o2 s -> b c o1 o2 s")
    normalizing_dict["cross_orientation_correlation_magnitude"] = com.pow(0.5)

    if plen_ps.n_scales > 1:
        doub_mags_var = torch.stack([m.var((-2, -1), correction=0) for m in doub_mags], -1)
        doub_sep_var = torch.stack([s.var((-2, -1), correction=0) for s in doub_sep], -1)
        if plen_ps.color_statistics:
            doub_mags_var = einops.rearrange(doub_mags_var, "b c o s -> b 1 (c o) s")
            doub_sep_var = einops.rearrange(doub_sep_var, "b c o s -> b 1 (c o) s")
        csm = einops.einsum(
            mags_var[..., :-1],
            doub_mags_var,
            "b c o1 s, b c o2 s -> b c o1 o2 s",
        )
        normalizing_dict["cross_scale_correlation_magnitude"] = csm.pow(0.5)
        csr = einops.einsum(
            reals_var[..., :-1],
            doub_sep_var,
            "b c o1 s, b c o2 s -> b c o1 o2 s",
        )
        normalizing_dict["cross_scale_correlation_real"] = csr.pow(0.5)
    else:
        normalizing_dict["cross_scale_correlation_magnitude"] = 1
        normalizing_dict["cross_scale_correlation_real"] = 1

    if plen_ps.color_statistics:
        # Color statistics don't have a channel axis in joint matrices.
        for key, value in normalizing_dict.items():
            if isinstance(value, torch.Tensor):
                normalizing_dict[key] = value.squeeze(1)

        # Additional color families use the real coefficients and expanded lowpass.
        # Correlation betwen real coefficients, same scale. Vacher stat (x)
        reals_var = reals_var.squeeze(1)
        cor = einops.einsum(reals_var, reals_var, "b o1 s, b o2 s -> b o1 o2 s")
        normalizing_dict["cross_orientation_correlation_real"] = cor.pow(0.5)

        # Correlation between lowpass residuals, shifted. Vacher stat (xi)
        # MATLAB divides the expanded lowpass by four before computing covariances
        # (colorTextureSynth/textureColorAnalysis.m, line 232).
        # Periodic shifts preserve each channel's variance.
        expanded_lowpass = po.process.expand(lowpass, 2) / 4
        lowpass_var = expanded_lowpass.var((-2, -1), correction=0)
        lowpass_var = einops.repeat(
            lowpass_var, "b c -> b (c shift)", shift=len(LOWPASS_SHIFTS)
        )
        lowpass = einops.einsum(lowpass_var, lowpass_var, "b o1, b o2 -> b o1 o2")
        normalizing_dict["cross_correlation_lowpass"] = lowpass.pow(0.5)
        # Correlation between coarsest scale real coefficients and lowpass image.
        # Vacher stat (xii)
        coarsest_lowpass = einops.einsum(
            reals_var[..., -1], lowpass_var, "b o1, b o2 -> b o1 o2"
        )
        normalizing_dict["cross_correlation_coarsest_scale_lowpass"] = (
            coarsest_lowpass.pow(0.5)
        )

    return normalizing_dict


def remove_redundant_and_normalize(
    matlab_rep: OrderedDict,
    use_true_correlations: bool,
    plen_ps: po.models.PortillaSimoncelli,
    normalizing_dict: dict,
) -> torch.Tensor:
    """Remove redundant stats from dictionary of representation, and normalize
    correlations

    Redundant stats fall in two categories: those that are not included at all
    anymore (e.g., magnitude means, extra zero placeholders), and those that
    are computed automatically (because of how the computation works) and then
    discarded (e.g., symmetries in autocorrelation). This function removes both.

    Additionally, if ``use_true_correlations=False``, we normalize the
    correlations. The matlab PS code did not do so, so that, e.g., the center
    value of the autocorrelations was the corresponding variance (rather than
    being normalized to 1). Originally, we supported both normalized and
    un-normalized, but now we only support the normalized version. Thus, to
    compare with the matlab outputs (and older plenoptic versions), need to
    normalize the auto- and cross-correlations.

    We also grab the center values of auto_correlation_reconstructed and
    create the new statistic std_reconstructed, as this information is
    important.

    Finally, we take the negative of half the cross_scale_correlation_real.
    When doubling the phase, Portilla-Simoncelli accidentally calculated the
    negative of the real component: they called atan2(real, imag), whereas
    atan2 receives the y-value (thus, the imaginary component) first. This
    caused the correlations between the real coefficients on one scale and the
    real coefficients on the next to be negative where they should be positive,
    and vice versa (this doesn't affect the magnitudes or the imaginary
    components on the next scale).

    This extends the helper in plenoptic/tests/test_models.py. Grayscale input
    uses the original legacy dictionary, including placeholder scales. Color
    input comes from matlab_to_plenoptic_dict_color, which already selects the
    active blocks. Color retains same-scale real correlations, applies the phase
    correction to every parent-channel block, and includes the extra families.
    The dictionary is updated in place in both cases.

    """
    # NOT NEEDED FOR COLOR: Color input has already had unused fields and padding
    # removed by its dictionary adapter; only the grayscale input needs removal
    # of unused stats.
    if not plen_ps.color_statistics:
        # Remove those stats that are not included at all.
        matlab_rep.pop("magnitude_means")
        matlab_rep.pop("cross_orientation_correlation_real")

        # Remove the 0 placeholders
        matlab_rep["cross_scale_correlation_magnitude"] = matlab_rep[
            "cross_scale_correlation_magnitude"
        ][..., :-1]
        matlab_rep["cross_orientation_correlation_magnitude"] = matlab_rep[
            "cross_orientation_correlation_magnitude"
        ][..., :-1]
        matlab_rep["cross_scale_correlation_real"] = matlab_rep[
            "cross_scale_correlation_real"
        ][..., : plen_ps.n_orientations, :, :-1]
        # if there are two orientations, there's some more 0 placeholders
        if plen_ps.n_orientations == 2:
            matlab_rep["cross_scale_correlation_real"] = matlab_rep[
                "cross_scale_correlation_real"
            ][..., :-1, :]

    # Correct the real half of each phase-doubled parent-channel block.
    # In the original implementation, a single slice gets all real coefficients,
    # but here real coefficients for different channels of the parents are combined
    # into one dimension and require more specific targeted indexing.
    n_channels = 3 if plen_ps.color_statistics else 1
    for channel in range(n_channels):
        # first real column for this channel
        i = channel * 2 * plen_ps.n_orientations
        # last real column for this channel
        j = i + plen_ps.n_orientations
        matlab_rep["cross_scale_correlation_real"][..., i:j, :] *= -1

    if not use_true_correlations:
        # Create std_reconstructed
        ctr_ind = plen_ps.spatial_corr_width // 2
        var_recon = matlab_rep["auto_correlation_reconstructed"][
            ..., ctr_ind, ctr_ind, :
        ].clone()
        matlab_rep["std_reconstructed"] = var_recon**0.5

        # Normalize the autocorrelations using their center values
        matlab_rep["auto_correlation_reconstructed"] /= var_recon[..., None, None, :]
        acm_ctr = matlab_rep["auto_correlation_magnitude"][
            ..., ctr_ind, ctr_ind, :, :
        ].clone()
        matlab_rep["auto_correlation_magnitude"] /= acm_ctr[..., None, None, :, :]

        # Create magnitude_std
        diag = torch.arange(plen_ps.n_orientations * n_channels)
        var_mags = matlab_rep["cross_orientation_correlation_magnitude"][
            ..., diag, diag, :
        ]
        matlab_rep["magnitude_std"] = var_mags.pow(0.5)
        if plen_ps.color_statistics:
            matlab_rep["magnitude_std"] = matlab_rep["magnitude_std"].unflatten(
                -2, (n_channels, plen_ps.n_orientations)
            )

        # The cross-correlations are normalized by the outer product of the
        # variances of the tensors that create them. We have created these and
        # saved them in normalizing dict, which we use here
        crosscorr_keys = [
            "cross_scale_correlation_real",
            "cross_scale_correlation_magnitude",
            "cross_orientation_correlation_magnitude",
        ]
        if plen_ps.color_statistics:
            # Normalize the PCA transformed image channels autocorrelations
            act_ctr = matlab_rep["auto_correlation_transformed"][
                ..., ctr_ind, ctr_ind
            ].clone()
            matlab_rep["auto_correlation_transformed"] /= act_ctr[..., None, None]
            # Add crosscorrelation keys specific to color model
            crosscorr_keys += [
                "cross_orientation_correlation_real",
                "cross_correlation_lowpass",
                "cross_correlation_coarsest_scale_lowpass",
            ]
        for k in crosscorr_keys:
            matlab_rep[k] = matlab_rep[k] / normalizing_dict[k]

    if plen_ps.color_statistics:
        # The adapter and derived statistics were added in a different order.
        matlab_rep = OrderedDict(
            (key, matlab_rep[key]) for key in plen_ps._necessary_stats_dict
        )
    # Finally, turn dict back into vector, removing redundant stats
    return plen_ps.convert_to_tensor(matlab_rep)


def test_matlab_plenoptic(image_path, n_scales, n_orientations, spatial_corr_width):
    image_path = pathlib.Path(image_path)
    img = 255 * po.load_images(image_path, as_gray=False).to(torch.float64)

    mat_path = f"matlab_statistics/matlab_{image_path.stem}_Nsc-{n_scales}_Nor-{n_orientations}_Na-{spatial_corr_width}.mat"
    mat = load_matlab_statistics(mat_path)

    # Compare the output of the PCA
    matlab_imPCA = torch.as_tensor(mat["imPCA"]).permute(2, 0, 1).unsqueeze(0)
    po_pca_img = po.process.PCA(img)(img)
    # sign is arbitrary, so take the absolute value
    torch.testing.assert_close(po_pca_img.abs(), matlab_imPCA.abs(), atol=3e-6, rtol=1e-8)

    # For comparing the stats, use the exact same PCA matrix as matlab, since
    # there are arbitrary sign flips.
    pca = po.process.PCA(img)
    pca.matrix.copy_(torch.as_tensor(mat["pcaMatrix"]).T)
    plen_ps = po.models.PortillaSimoncelli(img.shape[-2:], n_scales, n_orientations, spatial_corr_width, True, pca)
    matlab_rep = matlab_to_plenoptic_dict(mat["params"], n_scales, n_orientations)

    # Normalizing dictionary needs the PCA-transformed image! since that's what
    # is used to compute the various auto/cross-correlations
    norm_dict = construct_normalizing_dict(plen_ps, pca(img))
    matlab_rep = remove_redundant_and_normalize(matlab_rep, False, plen_ps, norm_dict)

    torch.testing.assert_close(matlab_rep, plen_ps(img), atol=1e-7, rtol=2e-4)


for img in ["d30_2089.png", "d30_2180.png", "d30_2189.png", "DSCF4315.png"]:
    for sc in [1, 2, 4]:
        print(img, sc)
        test_matlab_plenoptic(f"inputs/{img}", sc, 4, 7)
        
