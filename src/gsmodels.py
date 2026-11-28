import numpy as np
from tqdm import tqdm
from scipy.optimize import minimize, Bounds
from scipy.spatial.distance import pdist
import plots
import os

from typing import Callable, Tuple, List, Any
from numpy.typing import ArrayLike, NDArray


### DISTANCE METRICS ###==============================================###
### Euclidean Distance (default)
def euclidDist(x1, x2) -> float:
    return np.linalg.norm(x2 - x1)


### Euclidean with arc length r*theta (WARNING: Overflow likely when r = radius of Earth)
def euclidDist_arcLength(radius, x1, x2) -> float:
    # Add precision to avoid overflow
    x1 = np.array(x1).astype(np.float64)
    x2 = np.array(x2).astype(np.float64)
    # Convert Latitude to arc length if altitude involved
    if len(x1) > 1:
        x1[0] = np.deg2rad(x1[0]) * radius
        x2[0] = np.deg2rad(x2[0]) * radius
        # scale downward to help avoid overflow
        # x1 = x1 / 100
        # x2 = x2 / 100

    return np.linalg.norm(x2 - x1)


### Latitude difference uses distance of chord through sphere
def chordalDist(radius, x1, x2) -> float:
    if len(x1) > 1:  # More spatial distances
        lat1 = x1[0]
        lat2 = x2[0]
        dlat = 2 * radius * np.abs(np.sin(np.deg2rad(lat2 - lat1) * 0.5))
        return np.linalg.norm(np.append(x2[1:] - x1[1:], dlat))
    else:
        return 2 * radius * np.abs(np.sin(np.deg2rad(x2 - x1) * 0.5))[0]


### Modified Mahalanobis Distance (needed for kernel transformed ns functions)
def mahalDist(x1, x2, mat) -> float:
    return np.sqrt(np.array(x2 - x1).T @ np.linalg.inv(mat) @ np.array(x2 - x1))


#### Finding Empirical Variograms ###=====================================================###
### Generalized Function for getting Empirical Variograms ###
def getEmpVario(
    data_slice,
    coords: Tuple[ArrayLike, ...],
    axes: List[int],
    nbins,
    iso=True,
    azimuth=0,
    graph=False,
    graphTitle="",
    graphFilename="",
    dist: Callable[[Any, Any], float] = euclidDist,
    debug=False,
):
    """Gets empirical variogram over whatever axes entered with corresponding coordinate value lookups in \"coords\". Uses pdist to allow for arbitrary distance function"""
    ## Get Coordinate values lined up with filtered data values
    mask = ~np.isnan(data_slice)
    if not np.any(mask):  # Handle empty time slice
        return [], [], []

    values = data_slice[mask].flatten().reshape(-1, 1)
    if len(axes) <= 1:
        locations = np.array(
            [[coords[indices[axes[0]]]] for indices in np.argwhere(mask)]
        )
    else:
        locations = np.array(
            [
                [coords[axis][indices[axis]] for axis in axes]
                for indices in np.argwhere(mask)
            ]
        )

    ## Get Variogram Cloud
    cloudLags = pdist(locations, metric=dist)
    cloudGammas = 0.5 * (pdist(values, metric="euclidean") ** 2)

    ## Adjust for Anisotropy (if angles posible to find)
    if not iso and len(axes) > 1 and dist == "euclidean":
        ang_tol = 45  # Smoother than default value of 22.5

        # Take cosine distance between points and solve for angle (1 - cos(theta))
        cloudDirs = np.clip(1 - pdist(locations, metric="cosine"), -1, 1)
        cloudDirs = np.rad2deg(np.arccos(cloudDirs))

        # Filter cloud data for pairs with correct angles
        def angDist(theta1, theta2):
            dist = np.abs(theta1 % 360 - theta2 % 360)
            if dist > 180:
                dist = 360 - dist
            return dist

        filterFn = np.vectorize(
            lambda theta: angDist(theta, azimuth) < ang_tol
            or angDist(theta, azimuth + 180) < ang_tol
        )

        cloud_mask = filterFn(cloudDirs)
        cloudLags = cloudLags[cloud_mask]
        cloudGammas = cloudGammas[cloud_mask]
    if len(cloudLags) == 0:
        return [], [], []

    ## Bin cloud into empirical variogram
    maxLag = np.nanmax(cloudLags)
    bin_width = maxLag / (nbins - 1)

    # Start with points at same location
    mask = cloudLags == 0
    lags = np.array([0])
    gammas = np.array([np.mean(cloudGammas[mask]) if np.any(mask) else 0])
    npairs = np.array([np.sum(mask)])

    # Fill all other bins
    for bin_start in np.arange(0, maxLag, bin_width):
        # Get mask
        mask = (cloudLags > bin_start) & (cloudLags <= bin_start + bin_width)

        # Set Values
        lags = np.append(lags, bin_start + 0.5 * bin_width)
        gammas = np.append(gammas, np.mean(cloudGammas[mask]) if np.any(mask) else 0)
        npairs = np.append(npairs, np.sum(mask))

    # Correct to semi variogram
    gammas = 0.5 * gammas

    ## Plot empirical variogram on top of variogram cloud
    if graph:
        plots.plot_empVario(
            lags, gammas, npairs, cloudLags, cloudGammas, graphTitle, graphFilename
        )

    ## Return Empirical Variogram
    if debug:
        print("\n Lags, Semivars, # pairs")
        print(lags)
        print(gammas)
        print(npairs)

    return lags, gammas, npairs


### Get 2D Spatial Variogram ###
def getEmpVarioSpace(
    data_slice,
    xcoords,
    ycoords,
    nbins,
    axes=[1, 2],
    **kwargs,
):
    kwargs["coords"] = (xcoords, ycoords)
    kwargs["axes"] = axes
    if len(np.shape(data_slice)) == 2:
        kwargs["axes"] = [0, 1]
    kwargs["nbins"] = nbins
    return getEmpVario(data_slice, **kwargs)


### Get 1D Time Variogram ###
def getEmpVarioTime(
    data_slice,
    nbins,
    **kwargs,
):
    kwargs["coords"] = tuple([np.shape(data_slice)[0]])
    kwargs["axes"] = [0]
    kwargs["nbins"] = nbins
    return getEmpVario(data_slice, **kwargs)


#### Fitting To Empirical Variograms ###=====================================================###
### Weighted Least Squares (Stationary) ###
def wls(params, lags, vals, npairs, varfun: Callable):
    theor = varfun(params, lags)
    return sum(npairs * ((theor - vals) ** 2 / np.abs(theor + 0.0001)))


### Fit Stationary Co/Variogram Functions ###
def fitVarFun(
    guess, lags, vals, npairs, varfun: Callable, bds=[], freeze=[], method=None
):
    # Cancel fit if empty slice
    if len(lags) == 0:
        return (np.nan, np.nan, np.nan), -1

    # Choose parameter bounds if not given
    if len(bds) <= len(guess):
        bds = [(0, np.max(vals)), (0.001, np.max(lags)), (0, np.max(vals))]

    # Freeze some parameters through bound setting
    for i in range(len(freeze)):
        if freeze[i]:
            bds[i] = (guess[i], guess[i])

    # Restrict guesses to bounds
    for i in range(3):
        guess[i] = min(max(guess[i], bds[i][0]), bds[i][1])

    # Make bounds stay feasible in all calculations
    bounds = Bounds([b[0] for b in bds], [b[1] for b in bds], keep_feasible=True)

    # Find & Return optimal parameters
    res = minimize(
        wls,
        guess,
        args=(lags, vals, npairs, varfun),
        # bounds=bds,
        bounds=bounds,
        method=method,
    )
    return res.x, res.fun


### Geostatistical Interpolation Models ###=====================================================###
### Basic Variogram Functions ###
def varfun_basic(
    params, lag, vartype: int = 0, useCovar: bool = False, withNugget: bool = True
) -> float:
    """vartype = 0 (Gaussian), 1 (Exponential), 2 (Sine), 3 (Power)"""
    ## Correct for power
    if vartype == 3 and useCovar:
        useCovar = False

    ## Calculations
    if useCovar:  ## Covariance Formulas
        if vartype == 0:  # Gaussian
            ret = params[0] * np.exp(-((lag / params[1]) ** 2))
        elif vartype == 1:  # Exponential
            ret = params[0] * np.exp(-np.abs(lag / params[1]))
        elif vartype == 2:  # Sine
            temp = lag / params[1]
            ret = params[0] * (np.sin(temp) / temp)
        else:  # Error Return
            return 0
        if withNugget:  # Add Nugget
            ret -= params[2]
    else:  ## Variogram Formulas
        if vartype == 0:  # Gaussian
            ret = params[0] - params[0] * np.exp(-((lag / params[1]) ** 2))
        elif vartype == 1:  # Exponential
            ret = params[0] - params[0] * np.exp(-np.abs(lag / params[1]))
        elif vartype == 2:  # Sine
            temp = lag / params[1]
            ret = params[0] - params[0] * (np.sin(temp) / temp)
        elif vartype == 3:  # Power
            ret = params[0] * (lag ** params[1])
        else:  # Error Return
            return 0
        if withNugget:  # Add Nugget
            ret += params[2]

    ## Return
    return ret


def varfun_kernel(
    params,
    x1,
    x2,
    kernel1: NDArray,
    kernel2: NDArray,
    vartype: int = 0,
    useCovar: bool = False,
    withNugget: bool = True,
) -> float:
    """
    vartype defines stationary function to use at core (0 = Gaussian, 1 = Exponential, 2 = Sine)
    """
    ## Evaluate Core function
    comb = (kernel1 + kernel2) * 0.5
    lag = mahalDist(x1, x2, comb)
    if vartype == 0:  # Gaussian
        core = np.exp(-((lag / params[1]) ** 2))
    elif vartype == 1:  # Exponential
        core = np.exp(-np.abs(lag / params[1]))
    elif vartype == 2:  # Sine
        temp = lag / params[1]
        core = np.sin(temp) / temp
    else:  # Error Return
        return 0

    ## Apply kernel transformations
    ret = (
        (np.linalg.norm(kernel1) ** 0.25)
        * (np.linalg.norm(kernel2) ** 0.25)
        * (np.linalg.norm(comb) ** -0.5)
    ) * core

    # Apply sill and nugget
    if useCovar:  # Return Covariance
        ret *= params[0]
        if withNugget:
            ret -= params[2]
    else:  # Return semivariance
        ret = params[0] - params[0] * ret
        if withNugget:
            ret += params[2]
    return ret


### Base Object ###
class GSModel:
    ### Setup
    def __init__(
        self,
        params,
        name: str = "GS Model",
        useCovar: bool = True,
        dist: Callable = euclidDist,
        smooth: bool = False,
        getKernel: Callable | None = None,  # For nonstationary extensions
    ):
        self.name = name
        self.CMat = np.array([])
        self.params = params
        self.useCovar = useCovar
        self.dist = dist
        self.smooth = smooth

    def setData_direct(self, indices: ArrayLike, points: ArrayLike, values: ArrayLike):
        self.points = points
        self.values = values

        # Reset linear system
        self.CMat = np.array([])
        self.CMatInv = np.array([])

    def setData(self, val, coords: Tuple[ArrayLike, ...], axes: List[int]):
        indices = np.argwhere(~np.isnan(val))
        if len(axes) <= 1:
            self.points = np.array([[coords[index[axes[0]]]] for index in indices])
        else:
            self.points = np.array(
                [[coords[axis][index[axis]] for axis in axes] for index in indices]
            )
        self.values = val[~np.isnan(val)].ravel()

        # Reset linear system
        self.CMat = np.array([])
        self.CMatInv = np.array([])

    ### Define Co/Variogram
    def varfun(self, x1, x2, dist) -> float:
        return varfun_basic(self.params, dist(x1, x2), useCovar=self.useCovar)

    def varfun_fit(self, params, lag) -> float:
        return varfun_basic(params, lag)

    def fit(self, lags, vals, npairs, debug: bool = False, **fit_args):
        ## Perform WLS fit to empirical variogram
        newParams, funval = fitVarFun(
            self.params,
            lags,
            vals,
            npairs,
            lambda params, lag: self.varfun_fit(params, lag),
            **fit_args,
        )

        ## Debug report parameters found
        if debug:
            print(f"{self.name} Params = {newParams} (funval = {funval})")

        ## Set new parameters and return
        self.params = newParams
        return self.params, funval

    ### Get Covar/Semivar Matrix for kriging
    def getCMat(self, indices=None):
        ## Calculate full matrix if not calculated yet
        if self.CMat.size <= 0:
            ## Setup Matrix
            n = np.shape(self.points)[0]
            C = np.zeros((n, n))

            ## Fill Matrix Entries
            for i in range(n):
                for j in range(n):
                    C[i, j] = self.varfun(
                        self.points[i], self.points[j], dist=self.dist
                    )

            ## Avoid singular Matrix
            if self.smooth:
                C += np.diag([1e-4 * np.max(np.abs(C))] * n)

            ## Save Matrix
            self.CMat = C

        ## Give back entire matrix
        if indices is None:
            return np.copy(self.CMat)

        ## Give back submatrix specified by indices
        return np.copy(self.CMat)[np.ix_(indices, indices)]

    ### Generalized Kriging Function
    def krige(
        self,
        center,
        simple=False,
        window_size: float = 0,
        tolerance: float = 1e-15,
        points: ArrayLike | None = None,
        values: ArrayLike | None = None,
        indices: ArrayLike | None = None,
    ) -> Tuple[float, float, ArrayLike, float]:
        ## Get Points to work with
        if points is None:
            points = self.points
            values = self.values

        ## Apply Moving Window
        if window_size > 0:
            if indices is None:
                indices = np.argwhere(
                    [self.dist(point, center) <= window_size for point in self.points]
                )[:, 0]
            else:
                temp = np.argwhere(
                    [self.dist(self.points[i], center) <= window_size for i in indices]
                )[:, 0]
                indices = [indices[i] for i in temp]
            points = np.array([self.points[i] for i in indices])
            values = np.array([self.values[i] for i in indices])
        if points.size <= 0:  # Error Return if window too small
            return np.nan, np.nan, [], 0

        ## Get matrix and vector
        b = [self.varfun(center, point, self.dist) for point in points]
        C = self.getCMat(indices)

        ## Add Ordinary Kriging rows and columns
        if not simple:
            n = len(b)
            b = np.append(b, 1)
            C = np.append(
                np.append(C, np.ones((1, n)), axis=0), np.ones((n + 1, 1)), axis=1
            )
            C[-1, -1] = 0

        ## Get weights
        if indices is None:  # Use precomputed matrix inverse
            if self.CMatInv.size <= 0:
                self.CMatInv = np.linalg.inv(C)
            weights = self.CMatInv @ b
        else:  # Have to resolve since might be new window or region
            weights = np.linalg.solve(C, b)
        mu = 0
        if not simple:  # Take out Lagrange Multiplier
            mu = weights[-1]
            weights = weights[:-1]
            b = b[:-1]

        ## Calculate variance from weights
        if self.useCovar:
            kvar = C[0, 0] - weights.T @ b + mu
        else:
            kvar = weights.T @ b + mu

        ## Forgive negative variance within tolerance
        if kvar < 0 and kvar > -tolerance:
            kvar = 0

        ## Calculate kriging mean and then return
        kmean = weights.T @ values
        return kmean, kvar, weights, mu


### Basic Geostat Model ###
class GSBasic(GSModel):
    def __init__(self, params, vartype: int = 0, **model_args):
        """vartype = 0 (Gaussian), 1 (Exponential), 2 (Sine), 3 (Power)"""
        # Base Setup
        super().__init__(params, **model_args)
        self.vartype = vartype

        ## Mark as smooth if Gaussian or Sine
        if self.vartype == 0 or self.vartype == 2:
            self.smooth = True
        else:
            self.smooth = False

        ## Force semivariance for Power
        if self.vartype == 3:
            self.useCovar = False

    ## Define Co/Variogram
    def varfun(self, x1, x2, dist) -> float:
        return varfun_basic(self.params, dist(x1, x2), self.vartype, self.useCovar)

    def varfun_fit(self, params, lag) -> float:
        return varfun_basic(params, lag, self.vartype)


### Basic Sepperable Geostat Model ###
class GSBasicSep(GSModel):
    def __init__(self, params, vartypes: Tuple[int, ...] = (0,), **model_args):
        """vartype = 0 (Gaussian), 1 (Exponential), 2 (Sine), 3 (Power)"""
        # Base Setup
        super().__init__(params, **model_args)
        self.vartypes = vartypes

        ## Mark as smooth if Gaussian or Sine involved
        if 0 in self.vartypes or 2 in self.vartypes:
            self.smooth = True
        else:
            self.smooth = False

        ## Enforce semivar matrix if Power model involved
        if 3 in self.vartypes:
            self.useCovar = False

    ## Define Co/Variogram
    def varfun(self, x1, x2, dist) -> float:
        ret = 1  ## Multiply sub covariograms
        for i in range(len(self.vartypes)):
            ret *= varfun_basic(
                [1, self.params[i + 1], 0],
                dist(x1[i], x2[i]),
                self.vartypes[i],
                True,
                False,
            )

        ## Apply shared params and return
        ret = self.params[0] * ret - self.params[-1]
        if not self.useCovar:  # Return semivariance
            return self.params[0] - ret
        return ret  # Return covariance

    def varfun_fit(self, params, lag, vartype: int = 0) -> float:
        return varfun_basic(params, lag, vartype)

    def fit(self, lags, vals, npairs, debug: bool = False, **fit_args):
        """Requires lags, vals, and npairs be tuples with entree for each coordinate"""
        ## Perform WLS fits
        n = len(self.vartypes)
        param_sav = np.zeros((n + 2))
        funvals = np.array([])
        for i in range(n):
            # Fit to single coordinate empirical variogram
            newParams, funval = fitVarFun(
                [self.params[0], self.params[i + 1], self.params[-1]],
                lags[i],
                vals[i],
                npairs[i],
                lambda params, lag: self.varfun_fit(params, lag, self.vartypes[i]),
                **fit_args,
            )

            # Add/Save parameter values
            param_sav[0] = param_sav[0] + newParams[0]
            param_sav[i + 1] = newParams[1]
            param_sav[-1] = param_sav[-1] + newParams[2]

            # Save objective function value
            funvals = np.append(funvals, funval)
        # Average shared parameters
        param_sav[0] = param_sav[0] / n
        param_sav[-1] = param_sav[-1] / n

        ## Debug report parameters found
        if debug:
            print(f"{self.name} Params = {param_sav} (funvals = {funvals})")

        ## Set new parameters and return
        self.params = param_sav
        return self.params, funvals


### Basic Geostat Model with different co/varo functions for different regions ###
class GSBasicSplit(GSModel):
    def __init__(
        self,
        params: ArrayLike[ArrayLike, ...],
        vartypes: Tuple[int, ...] = (0,),
        loc_filters: Tuple[Callable, ...] = tuple(),
        **model_args,
    ):
        """vartype = 0 (Gaussian), 1 (Exponential), 2 (Sine), 3 (Power), -1 (NS with Kernel)"""
        # Base Setup
        super().__init__(params, **model_args)
        self.vartypes = vartypes

        ## Mark as smooth if Gaussian or Sine
        if 0 in self.vartypes or 2 in self.vartypes:
            self.smooth = True
        else:
            self.smooth = False

        ## Force semivariance for Power
        if 3 in self.vartypes:
            self.useCovar = False

        ## Setup Regions
        self.setRegions(loc_filters)

    ### Split up into regions
    def setRegions_direct(
        self,
        regions: Tuple[Any, ...],
        loc_filters: Tuple[Callable, ...],
    ):
        """
        Region = Tuple of Index Lists.
        loc_filters = Tuple of filters callable on point locations.
        value_filters = Tuple of filters callable on point values.
        """
        self.regions = regions
        self.loc_filters = loc_filters

    def setRegions(self, loc_filters: Tuple[Callable, ...]):
        self.regions = tuple()
        self.loc_filters = loc_filters
        for i in range(len(loc_filters)):
            ## Apply filter to populate region point indices
            loc_mask = [loc_filters[i](point) for point in self.points]
            self.regions += (np.argwhere(loc_mask)[:, 0],)

    def getRegion(self, loc):
        if len(self.regions) == 0:
            return 0  # No regions means use full set of points and only set of params
        for i in range(len(self.regions)):
            if len(self.loc_filters) > i and self.loc_filters[i](loc):
                return i  # Region index found for location
        return -1  # Location is not in a defined region

    ## Define Co/Variogram
    def varfun(self, x1, x2, dist) -> float:
        x1_reg = self.getRegion(x1)
        if x1_reg != self.getRegion(x2) or x1_reg < 0:
            return 0  ## Junk return since points in diff regions or no region
        return varfun_basic(
            self.params[x1_reg], dist(x1, x2), self.vartypes[x1_reg], self.useCovar
        )

    def varfun_fit(self, params, lag, vartype: int = 0) -> float:
        return varfun_basic(params, lag, vartype)

    def fit(self, lags, vals, npairs, debug: bool = False, **fit_args):
        """Requires lags, vals, and npairs be tuples with entree for each region"""
        ## Perform WLS fits
        n = len(self.vartypes)
        funvals = np.array([])
        for i in range(n):
            # Adjust bounds for power
            if self.vartypes[i] == 3:
                bds_sav = []
                if "bds" in fit_args.keys():
                    bds_sav = fit_args["bds"]
                fit_args["bds"] = [(0, np.inf), (0, 2), (0, np.max(vals[i]))]

            # Fit to region's empirical variogram
            newParams, funval = fitVarFun(
                self.params[i],
                lags[i],
                vals[i],
                npairs[i],
                lambda params, lag: self.varfun_fit(params, lag, self.vartypes[i]),
                **fit_args,
            )

            # Restore bounds
            if self.vartypes[i] == 3:
                fit_args["bds"] = bds_sav

            # Save parameter values
            self.params[i] = newParams

            # Save objective function value
            funvals = np.append(funvals, funval)

        ## Debug report parameters found
        if debug:
            print(f"{self.name} Params = {self.params} (funvals = {funvals})")

        ## Return
        return self.params, funvals

    ### Kriging with consideration restricted to Regions
    def krige(
        self,
        center,
        simple=False,
        window_size: float = 0,
        tolerance: float = 1e-15,
        points: ArrayLike | None = None,
        values: ArrayLike | None = None,
        indices: ArrayLike | None = None,
        region_clip: bool = True,
    ) -> Tuple[float, float, ArrayLike, float]:
        ## Get Points if not given explicitly
        if points is None:
            points = self.points
            values = self.values
            indices = None

        ## Filter down to points in center's region
        if region_clip and len(self.regions) > 0:
            index = self.getRegion(center)
            if index >= 0:
                indices = self.regions[index]
                points = np.array([self.points[i] for i in indices])
                values = np.array([self.values[i] for i in indices])
            else:  # Not in any region so empty return
                return np.nan, np.nan, []

        ## Give back to Generalize Kriging Function
        return super().krige(
            center, simple, window_size, tolerance, points, values, indices
        )


### Nonstationary Geostat Model with different kernels for different regions (or windows if ad-hoc used) ###
class GSKernel(GSBasicSplit):
    def __init__(
        self,
        params: List,
        vartype: int = 0,
        loc_filters: Tuple[Callable, ...] = tuple(),
        **model_args,
    ):
        """vartype = 0 (Gaussian), 1 (Exponential), 2 (Sine), 3 (Power), -1 (NS with Kernel)"""
        # Base Setup
        super().__init__([params], (vartype,), loc_filters, **model_args)
        self.vartype = vartype

        ## Mark as smooth if Gaussian or Sine
        if self.vartype == 0 or self.vartype == 2:
            self.smooth = True
        else:
            self.smooth = False

        ## Force semivariance for Power
        if self.vartype == 3:
            self.useCovar = False

        ## Have save for stationary covariance matrix
        self.KMat = np.array([])

        ## Setup for Ad-Hoc Kriging (WORK IN PROGRESS)
        # self.adhoc = adhoc_window_size > 0
        # self.window_size = adhoc_window_size

    def setData_direct(self, indices: ArrayLike, points: ArrayLike, values: ArrayLike):
        super().setData_direct(indices, points, values)
        self.KMat = np.array([])  # Reset stationary covariance matrix

    def setData(self, val, coords: Tuple[ArrayLike, ...], axes: List[int]):
        super().setData(val, coords, axes)
        self.KMat = np.array([])  # Invalid so reset

    ## Define Kernel Function
    def getKernel(self, indices=None):
        ## Calculate full matrix of kernels if not calculated yet
        if self.KMat.size <= 0:
            ## Setup Matrix
            n = np.shape(self.points)[0]
            K = np.zeros((n, n))

            ## Fill Matrix Entries
            for i in range(n):
                for j in range(n):
                    K[i, j] = self.varfun_stat(
                        self.points[i], self.points[j], dist=self.dist
                    )

            ## Save Matrix
            self.KMat = K

        ## Give back entire matrix
        if indices is None:
            return np.copy(self.KMat)

        ## Give back submatrix specified by indices
        return np.copy(self.KMat)[np.ix_(indices, indices)]

    ## Define Kernel affected co/variogram
    def varfun(self, x1, x2, dist) -> float:
        x1_reg = self.getRegion(x1)
        x2_reg = self.getRegion(x2)

        if x1_reg == x2_reg:
            ## Simpler return since same kernels causes canceling
            return varfun_basic(
                self.params,
                mahalDist(x1, x2, self.getKernel(self.regions[x1_reg])),
                self.vartype,
                self.useCovar,
            )

        if x1_reg < 0 or x2_reg < 0:
            return 0  ## Error Return

        return varfun_kernel(
            self.params,
            x1,
            x2,
            self.getKernel(self.regions[x1_reg]),
            self.getKernel(self.regions[x2_reg]),
            self.vartype,
            self.useCovar,
        )

    def varfun_stat(self, x1, x2, dist) -> float:
        return varfun_basic(self.params, dist(x1, x2), self.vartype, self.useCovar)

    def fit(self, lags, vals, npairs, debug: bool = False, **fit_args):
        ## Fit by region and then average parameters
        n = len(self.regions)
        self.vartypes = (self.vartype,) * n
        self.params = self.params * n

        paramsByRegion, _ = super().fit(lags, vals, npairs, debug=False, **fit_args)
        self.params = np.mean(paramsByRegion, axis=0)

        if debug:
            print(
                f"{self.name} Params = {self.params}\n\tAveraged from per region params: {paramsByRegion}"
            )

        ## Return
        return self.params, np.nan

    ### Kriging with Ad-Hoc kernel estimations (WORK IN PROGRESS)
    def krige(
        self,
        center,
        simple=False,
        window_size: float = 0,
        tolerance: float = 1e-15,
        points: ArrayLike | None = None,
        values: ArrayLike | None = None,
        region_clip: bool = False,
        adhoc_window_size: float = 0,
    ) -> Tuple[float, float, ArrayLike, float]:
        ## If Ad-Hoc kernel estimation, set regions to ad-hoc windows
        ## BLANK

        ## Give back to Generalize Kriging Function (use all points by default)
        return super().krige(
            center,
            simple,
            window_size,
            tolerance,
            points,
            values,
            region_clip=region_clip,
        )


### Generating Kriging Maps ###=====================================================###
def getKrigingMap(
    model: GSModel,
    xgrid,
    ygrid,
    load=False,
    save=True,
    filename="",
    debug: bool = False,
    **krig_args,
):
    # Setup Grid and containers
    nx = len(xgrid)
    ny = len(ygrid)
    kmean = np.zeros((nx, ny))
    kvar = np.zeros((nx, ny))

    # Make sure model's saved inverse is recalculated
    model.CMatInv = np.array([])

    # Kriging Loop
    if not load:  # Calculate values
        for ix, iy in tqdm([(x, y) for x in range(nx) for y in range(ny)]):
            target = [xgrid[ix], ygrid[iy]]
            m, v, weights, lagrange = model.krige(target, **krig_args)

            ## Catch and indicate obvious errors
            if debug and (v == np.nan or m == np.nan or v < 0):
                print(
                    f"WARNING: Invalid kriging results at field[{ix}, {iy}]:\n\tMean = {m}\n\tVar = {v}\n\tWeights = {weights}\n\tLagrange Factor = {lagrange}"
                )
                v = np.nan

            ## Fill in values
            kmean[ix, iy] = m
            kvar[ix, iy] = v
    else:  # Load precalculated values
        if os.path.exists(f"{filename}_kmean.npy"):
            kmean = np.load(f"{filename}_kmean.npy")
            kvar = np.load(f"{filename}_kvar.npy")
        else:  # Error with loading
            print(
                f'ERROR: Could not find "{filename}_kmean.npy" or "{filename}_kvar.npy"'
            )
            return np.array([]), np.array([])

    # Return data
    if save:
        np.save(f"{filename}_kmean", kmean)
        np.save(f"{filename}_kvar", kvar)
    return kmean, kvar
