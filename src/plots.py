import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as pltanim
from matplotlib.image import NonUniformImage, PcolorImage
import scipy.stats as st
import statsmodels.graphics.gofplots as stg

from xarray.core.dataset import Dataset
from numpy.typing import NDArray
from typing import Callable

### Useful Plotting Constants ###
maxRadius = 500


def plot_getDefaultRanges(ds: Dataset, dim, varname: str, hop: int = -1):
    if hop <= 0:
        hop = {"time": 24, "lat": 6, "alt": 10, "chord": 6}[varname]
    ticks = np.append(ds[varname].values[:dim:hop], ds[varname].values[dim - 1])
    ticklabels = np.append(
        ds[f"{varname}_labels"].values[::hop, 0], ds[f"{varname}_labels"].values[-1, 0]
    )
    return ticks, ticklabels


### GENERAL HEATMAP PLOTTING ###
def plot_heatmap(
    ds: Dataset,
    val: NDArray,
    title: str = "_",
    filename: str = "untitled",
    # Horizontal Axis
    hval=None,
    hname: str = "lat",
    hvarname: str = "Latitude",
    haxis: int = 1,
    hrange=None,
    hlabels=None,
    hlabelrot: float = 0,
    hstretch: NDArray = np.array([]),
    # Vertical Axis
    vval=None,
    vname: str = "alt",
    vvarname: str = "Altitude",
    vaxis: int = 2,
    vrange=None,
    vlabels=None,
    vlabelrot: float = 0,
    vstretch: NDArray = np.array([]),
    # Hidden axis
    z: int = -1,
    zname: str = "time",
    zvarname: str = "Time",
    zaxis: int = 0,
    # Control Visuals
    anim: bool = False,
    gax=None,
    cmap="jet",
    cbar_loc="bottom",
    cbar_shrink=1,
    save: bool = True,
):
    """
    Plotting heatmap of data variable on Vertical coord vs Horizontal coord
    filename must NOT have extension
    z = -1 means average over hidden time axis (otherwise just 1 slice at index z)
    anim indicates if will also make gif with changing elevation
    if gax != None then don't make a figure and just plot to given axis
    """
    ## Setup Plot
    if gax is None:
        fig, ax = plt.subplots(1, 1)
        fig.set_size_inches(8, 8)
        fig.set_dpi(100)
        fig.suptitle(title)
    else:
        fig = None
        ax = gax
        ax.set_title(title)

    ## Setup image
    im = NonUniformImage(ax, interpolation="nearest", cmap=cmap, origin="lower")
    if hval is None:
        hval = ds[hname].values
    if vval is None:
        vval = ds[vname].values

    if hstretch.size > 0 and vstretch.size <= 0:
        # Make uniform vertical stretch
        vstretch = np.append([vval[0]], np.diff(vval)) / np.max(vval)
    if hstretch.size <= 0 and vstretch.size > 0:
        # Make uniform horizontal stretch
        hstretch = np.append([hval[0]], np.diff(hval)) / np.max(hval)
    if hstretch.size > 0 and vstretch.size > 0:
        # arbitrarily stretch rectangular pixels (WIP)
        im = PcolorImage(ax, cmap=cmap)
        hval = np.append(hval - 0.5 * hstretch * hval, hval[-1])
        vval = np.append(vval - 0.5 * vstretch * vval, vval[-1])

    ax.add_image(im)
    im.set_clip_path(ax.patch)

    ## Align array dimensions
    if (vaxis, haxis, zaxis) != (0, 1, 2):
        dim = np.shape(val)
        if len(dim) >= 3:  # Remap elements to standard indices
            newVal = np.ndarray((dim[vaxis], dim[haxis], dim[zaxis]))
            for indices in np.argwhere(np.ones(dim)):
                newVal[indices[vaxis], indices[haxis], indices[zaxis]] = val[
                    tuple(indices)
                ]
            val = newVal
        elif haxis != 1:  # Just flip axes if needed for 2D
            val = val.T

    ## Plot default frame (saved statically)
    if z < 0:
        if len(np.shape(val)) >= 3:  # Plot average over z
            im.set_data(
                hval,
                vval,
                np.nanmean(val, axis=2),
            )
            ax.set_title(f"Average Over {zvarname}")
        else:  # Plot directly if only 2 dimensional
            im.set_data(
                hval,
                vval,
                val,
            )
            anim = False
    else:  # Plot indicated frame one
        im.set_data(
            hval,
            vval,
            val[:, :, z],
        )
        ax.set_title(f"{zvarname} = {ds[f'{zname}_labels'].values[z, 1]}")

    ## Define animation (looping over time)
    def animate(frame, *fargs):
        im.set_data(
            hval,
            vval,
            val[:, :, frame],
        )
        ax.set_title(f"{zvarname} = {ds[f'{zname}_labels'].values[frame, 1]}")
        return im

    ## Setup axis labels
    dim = np.shape(val)
    if hrange is None:
        hrange, hlabels = plot_getDefaultRanges(ds, dim[1], hname)
    if vrange is None:
        vrange, vlabels = plot_getDefaultRanges(ds, dim[0], vname)

    ## Setup ticks, labels, and colorbar
    ax.set_xticks(hrange)
    ax.set_xticklabels(hlabels, rotation=hlabelrot)
    ax.set_xlabel(hvarname)
    ax.set_xlim(hrange[0], hrange[-1])

    ax.set_yticks(vrange)
    ax.set_yticklabels(vlabels, rotation=vlabelrot)
    ax.set_ylabel(vvarname)
    ax.set_ylim(vrange[0], vrange[-1])

    ax.set_aspect("auto")
    plt.colorbar(im, location=cbar_loc, shrink=cbar_shrink)

    ## File saving
    if save and fig is not None:
        ## Save default frame statically
        fig.savefig(filename + ".png")

        if anim:
            ## Save animation
            animation = pltanim.FuncAnimation(
                fig, animate, np.shape(val)[2], blit=False
            )
            animation.save(filename + ".gif")

    ## Return graph objects
    return fig, ax, im, animate


### VERTICAL VERSUS HORIZONTAL PLOTTING ###
def plot_VertHorz(
    ds: Dataset,
    val: NDArray,
    title: str = "_",
    filename: str = "untitled",
    # coordinate names
    hname: str = "lat",
    vname: str = "alt",
    tname: str = "time",
    # Pass onto heatmap plotter
    **kwargs,
):
    """
    Plotting heatmap of data variable on Vertical coord vs Horizontal coord
    filename must NOT have extension
    z = -1 means average over hidden time axis (otherwise just 1 slice at index z)
    anim indicates if will also make gif with changing time
    if gax != None then don't make a figure and just plot to given axis
    """
    ## Adjust heatmap arguments
    kwargs["hname"] = hname
    kwargs["vname"] = vname
    kwargs["zname"] = tname
    if (
        "hlabelrot" not in kwargs
        and "hlabels" in kwargs
        and len(kwargs["hlabels"][0]) > 7
    ):
        kwargs["hlabelrot"] = 20
    kwargs["cbar_shrink"] = 0.75

    ## Plot
    return plot_heatmap(ds, val, title, filename, **kwargs)


### TIME VERSUS HORIZONTAL PLOTTING ###
def plot_TimeHorz(
    ds: Dataset,
    val: NDArray,
    title: str = "_",
    filename: str = "untitled",
    # time coordinate
    tname: str = "time",
    tvarname: str = "Time",
    taxis: int = 0,
    trange=None,
    tlabels=None,
    tlabelrot: float = 20,
    tstretch: NDArray = np.array([]),
    # hidden axis
    z: int = -1,
    zname: str = "alt",
    zvarname: str = "Altitude",
    zaxis: int = 2,
    # Catch keyword arguments
    anim: bool = False,
    save: bool = True,
    # Pass onto heatmap plotter
    **kwargs,
):
    """
    Plotting heatmap of data variable on Time coord vs Horizontal coord
    filename must NOT have extension
    z = -1 means average over hidden vertical axis (otherwise just 1 slice at index z)
    anim indicates if will also make gif with changing vertical coord
    if gax != None then don't make a figure and just plot to given axis
    """
    ## Adjust heatmap arguments
    (
        kwargs["vname"],
        kwargs["vvarname"],
        kwargs["vaxis"],
        kwargs["vrange"],
        kwargs["vlabels"],
        kwargs["vlabelrot"],
        kwargs["vstretch"],
    ) = tname, tvarname, taxis, trange, tlabels, tlabelrot, tstretch

    (
        kwargs["z"],
        kwargs["zname"],
        kwargs["zvarname"],
        kwargs["zaxis"],
    ) = z, zname, zvarname, zaxis

    if (
        "hlabelrot" not in kwargs
        and "hlabels" in kwargs
        and len(kwargs["hlabels"][0]) > 7
    ):
        kwargs["hlabelrot"] = 20
    kwargs["cbar_loc"] = "right"

    ## Plot
    kwargs["save"] = False
    kwargs["anim"] = False
    frames = np.shape(val)[zaxis]
    fig, ax, im, animate = plot_heatmap(ds, val, title, filename, **kwargs)

    ## Adjust axis for side colorbar
    left, b, w, h = ax.get_position().bounds
    ax.set_position([left + 0.025 * w, b, w, h])

    ## File saving
    if save and fig is not None:
        ## Save default frame statically
        fig.savefig(filename + ".png")

        if anim:
            ## Save animation
            animation = pltanim.FuncAnimation(fig, animate, frames, blit=False)
            animation.save(filename + ".gif")

    ## Return
    return fig, ax, im, animate


### PLOTTING AVERAGES OVER TIME CHUNKS (WIP) ###
def plot_avgOverTime(
    ds: Dataset,
    val: NDArray,
    title: str = "_",
    filename: str = "untitled",
    tjump: int = 12,
    twrap: bool = True,
    tname: str = "month",
    anim: bool = True,
    save: bool = True,
    **vertHorzArgs,
):
    """
    NOTE: Unlike other plot function this one needs (time, horz, vert)
    when tjump = k >= 0:
    twrap = T means averaging points every k units (so k time slices)
    twrap = F means averaging every k consective points (so T/k time slices)
    """
    ## Setup Plot
    fig, (ax1, ax2) = plt.subplots(1, 2)
    fig.set_size_inches(12, 6)
    fig.set_dpi(100)
    fig.suptitle(title)

    ## Calculate averages
    dim = np.shape(val)
    if twrap:  # Average of every tjump point
        avgs = np.ndarray((tjump, dim[1], dim[2]))
        numPoints = np.ndarray(np.shape(avgs))
        labels = ds[f"{tname}_labels"].values[:tjump, 1]

        for i in range(tjump):
            valSlice = val[i::tjump, :, :]
            avgs[i, :, :] = np.nanmean(valSlice, axis=0)
            numPoints[i, :, :] = np.sum(~np.isnan(valSlice), axis=0)
    else:  # Average tjump points at a time
        avgs = np.ndarray((int(np.ceil(dim[0] / tjump)), dim[1], dim[2]))
        numPoints = np.ndarray(np.shape(avgs))
        labels = ds[f"{tname}_labels"].values[::tjump, 1]

        for i in range(np.shape(avgs)[0]):
            valSlice = val[i * tjump : (i * tjump + tjump), :, :]
            avgs[i, :, :] = np.nanmean(valSlice, axis=0)
            numPoints[i, :, :] = np.sum(~np.isnan(valSlice), axis=0)

    ## Plot First Frame
    vertHorzArgs["save"] = False
    vertHorzArgs["anim"] = False
    vertHorzArgs["z"] = 0
    vertHorzArgs["gax"] = ax1
    _, _, im1, anim1 = plot_VertHorz(ds, avgs, **vertHorzArgs)
    ax1.set_title(f"{labels[0]} Average")

    vertHorzArgs["gax"] = ax2
    vertHorzArgs["cmap"] = "gray"
    _, _, im2, anim2 = plot_VertHorz(ds, numPoints, **vertHorzArgs)
    ax2.set_title("Number of Points Averaged")
    ax2.set_ylabel("")

    ## Define animation (looping over time)
    def animate(frame, *fargs):
        im1 = anim1(frame)
        im2 = anim2(frame)
        ax1.set_title(f"{labels[frame]} Average")
        ax2.set_title(f"Number of Points Averaged")
        return im1, im2

    if save:
        ## Save first frame
        fig.savefig(filename + ".png")

        if anim:
            ## Save animation
            animation = pltanim.FuncAnimation(
                fig, animate, np.shape(avgs)[0], blit=False, interval=500
            )
            animation.save(filename + ".gif")


### EMPIRICAL VARIOGRAM PLOTTING ###
def plot_empVario(empLags, empVals, empPairs, cloudLags, cloudVals, title, filename):
    # Setup Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title(title)
    ax.set_xlabel("Lag")
    ax.set_ylabel("Semivariance")
    radScale = maxRadius / np.max(empPairs)

    # Make plots
    ax.scatter(cloudLags, cloudVals, s=5, c="b", ec="none", alpha=0.25)
    ax.scatter(
        empLags,
        empVals,
        s=(empPairs * radScale),
        c="gold",
        ec="k",
        label=f"Empirical ({len(empLags)} bins)",
    )
    ax.legend()

    # Save plot
    fig.savefig(filename + ".png")


### PLOTTING ISOTROPIC VARIOGRAM FITS ###
def plot_varioFit(
    lags,
    vals,
    npairs,
    model: list[Callable],
    modelName: list[str],
    yname,
    title="",
    filename="",
    gax=None,
):
    ## Setup Plot
    if gax is None:
        fig, ax = plt.subplots(1, 1)
        fig.set_size_inches(8, 8)
        fig.set_dpi(100)
        fig.suptitle(title)
    else:
        fig = None
        ax = gax
        ax.set_title(title)
    ax.set_xlabel("Lag")
    ax.set_ylabel(yname)
    radScale = maxRadius / np.max(npairs)

    # Make plots
    ax.scatter(
        lags,
        vals,
        s=(npairs * radScale),
        c="gold",
        ec="k",
        label=f"Empirical ({len(lags)} bins)",
    )
    lagrange = np.linspace(0, np.max(lags) * 1.25, 100)
    for i in range(len(modelName)):
        ax.plot(lagrange, model[i](lagrange), label=modelName[i])
    ax.legend()

    # Save graph
    if fig is not None:
        fig.savefig(filename + ".png")


### PLOTTING ANISOTROPIC VARIOGRAM FITS ###
def plot_varioFit_aniso(
    majorData,
    minorData,
    majorModel: Callable,
    minorModel: Callable,
    modelName: str,
    yname,
    title,
    filename,
):
    # Setup Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title(title)
    ax.set_xlabel("Lag")
    ax.set_ylabel(yname)

    # Make plots for Major direction
    lags, vals, npairs = majorData
    radScale = maxRadius / np.max(npairs)

    ax.scatter(
        lags,
        vals,
        s=(npairs * radScale),
        c="darkorange",
        ec="k",
        label=f"Empirical ({len(lags)} bins)",
        zorder=5,
        alpha=0.5,
    )

    lagrange = np.linspace(0, np.max(lags) * 1.25, 100)
    ax.plot(
        lagrange,
        majorModel(lagrange),
        c="darkorange",
        label=f"{modelName} (Major Direction)",
    )

    # Make plots for Minor direction
    lags, vals, npairs = minorData
    radScale = maxRadius / np.max(npairs)

    ax.scatter(
        lags,
        vals,
        s=(npairs * radScale),
        c="royalblue",
        ec="k",
        label=f"Empirical ({len(lags)} bins)",
        zorder=5,
        alpha=0.5,
    )

    lagrange = np.linspace(0, np.max(lags) * 1.25, 100)
    ax.plot(
        lagrange,
        minorModel(lagrange),
        c="royalblue",
        label=f"{modelName} (Minor Direction)",
    )

    # Save graph
    fig.savefig(filename + ".png")


### WIP KRIGE PLOTTING FUNCTIONS ###=========================================###
def graphKrigWeights(points, weights, center, target, kvar=-1, sill=-1, filename=""):
    fig = plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(weights)
    plt.title("SK weights")

    plt.subplot(1, 2, 2)
    plt.scatter(
        points[:, 0],
        points[:, 1],
        s=np.abs(weights),
    )
    plt.scatter(center[0], center[1], marker="*", c="red")
    fig.savefig(filename + ".png")
    # plt.show()

    print("Center point used: ", target)
    if kvar >= 0 and sill >= 0:
        print(
            f"Kriging st.dev., sqrt sill = [{np.sqrt(kvar):.4f}, {np.sqrt(sill):.4f}]"
        )


def graphKrigMaps(
    ds,
    kmean,
    kvar,
    globalmean,
    filename="",
    meanLabel="Kriging Mean",
    varLabel="Kriging Variance",
    graphTitle="Kriging Results",
    graphSubTitle="",
    original=[],
    original_points=[],
    original_check: bool = False,
    original_show: bool = False,
    logvar: bool = False,
    **kwargs,
):
    if logvar:
        varLabel = varLabel + " (Logarithmic)"
        kvar = np.log(kvar)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
    plot_VertHorz(ds, kmean, meanLabel, gax=ax1, **kwargs)
    plot_VertHorz(ds, kvar, varLabel, gax=ax2, **kwargs)
    ax2.set_ylabel("")

    if not graphSubTitle:
        fig.suptitle(graphTitle)
    else:
        fig.suptitle(f"{graphTitle}\n{graphSubTitle}")
        # Lower Axes Position
        pos1 = ax1.get_position()
        pos1.y0 -= 0.03
        pos1.y1 -= 0.03
        pos2 = ax2.get_position()
        pos2.y0 -= 0.03
        pos2.y1 -= 0.03
        ax1.set_position(pos1)
        ax2.set_position(pos2)

    ## Evaulate Numerical Error in interpolations
    if original_check and len(original) > 0:
        # Match shape of original and clear out nan locations
        hop = np.array(
            (np.array(kmean.shape) - 1) / (np.array(original.shape) - 1),
            dtype=int,
        )
        reduced = kmean[:: hop[0], :: hop[1]]
        mask = ~np.isnan(original) & ~np.isnan(reduced)
        flattened = original[mask]
        reduced = reduced[mask]

        # Get differences and relative error
        if reduced.size > 0:
            dif = np.abs(reduced - flattened)
            rel = np.array([])
            for i in np.nonzero(flattened):
                rel = np.append(rel, dif[i] / flattened[i])
            print(f"For {reduced.size} valid points:")
            print(
                f"\tDifferences: Min = {np.min(dif):.3e}, Avg = {np.mean(dif):.3e}, Max = {np.max(dif):.3e}"
            )
            print(
                f"\tRelative Error: Min = {np.min(rel):.3f}, Avg = {np.mean(rel):.3f}, Max = {np.max(rel):.3f}"
            )
        else:
            print("\tERROR: no points to compare error with")

    ## Display field scatterplot fields over top
    if original_show and len(original) > 0:
        vmin, vmax = ax1.get_images()[0].get_clim()
        ax1.scatter(
            original_points[:, 0],
            original_points[:, 1],
            c=original[~np.isnan(original)].ravel(),
            s=8,
            vmin=vmin,
            vmax=vmax,
        )
    fig.savefig(filename + ".png")
    print("Global mean=", globalmean)
