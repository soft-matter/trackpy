import os
import unittest

import numpy as np
import pandas as pd
from pandas import Series, DataFrame

import trackpy
from trackpy import plots
from trackpy.utils import suppress_plotting, fit_powerlaw
from trackpy.tests.common import StrictTestCase

# Quiet warnings about Axes not being compatible with tight_layout
import warnings
warnings.filterwarnings("ignore", message="This figure includes Axes that are not compatible with tight_layout")

path, _ = os.path.split(os.path.abspath(__file__))

try:
    import pims
except ImportError:
    PIMS_AVAILABLE = False
else:
    PIMS_AVAILABLE = True


def _skip_if_no_pims():
    if not PIMS_AVAILABLE:
        raise unittest.SkipTest('PIMS not installed. Skipping.')


class TestPlots(StrictTestCase):
    def setUp(self):
        # older matplotlib may raise an invalid error
        np.seterr(invalid='ignore')
        self.sparse = pd.DataFrame(np.load(
            os.path.join(path, 'data', 'sparse_trajectories.npy')))

    def test_labeling_sparse_trajectories(self):
        suppress_plotting()
        plots.plot_traj(self.sparse, label=True)

    def test_ptraj_empty(self):
        suppress_plotting()
        f = lambda: plots.plot_traj(DataFrame(columns=self.sparse.columns))
        self.assertRaises(ValueError, f)

    def test_ptraj_unicode_labels(self):
        # smoke test
        plots.plot_traj(self.sparse, mpp=0.5)

    def test_ptraj_t_column(self):
        suppress_plotting()
        df = self.sparse.copy()
        cols = list(df.columns)
        cols[cols.index('frame')] = 'arbitrary name'
        df.columns = cols
        plots.plot_traj(df, t_column='arbitrary name')

    def test_ptraj3d(self):
        sparse3d = self.sparse.copy()
        sparse3d['z'] = 0
        # smoke test
        plots.plot_traj3d(sparse3d)

    def _check_mpp(self, plot_func, get_coords, ndim=2, **kwargs):
        """Coordinates read back from the axes must be in units of mpp."""
        import matplotlib.pyplot as plt
        traj = DataFrame({'x': [100., 110., 120., 50., 60., 70.],
                          'y': [20., 30., 40., 80., 81., 82.],
                          'z': [1., 2., 3., 4., 5., 6.],
                          'frame': [0, 1, 2, 0, 1, 2],
                          'particle': [0, 0, 0, 1, 1, 1]})
        original = traj.copy()
        for mpp in [None, 0.1]:
            fig = plt.figure()
            try:
                ax = fig.add_subplot(projection='3d' if ndim == 3 else None)
                plot_func(traj, mpp=mpp, ax=ax, **kwargs)
                actual, expected = get_coords(ax, traj)
                scale = 1 if mpp is None else mpp
                np.testing.assert_allclose(actual, scale*np.array(expected))
            finally:
                plt.close(fig)
        # The input should not be rescaled in place
        pd.testing.assert_frame_equal(traj, original)

    def test_scatter_mpp(self):
        def get_coords(ax, traj):
            return ax.lines[0].get_xydata(), traj[['x', 'y']].values
        self._check_mpp(plots.scatter, get_coords)

    def test_scatter3d_mpp(self):
        def get_coords(ax, traj):
            return (np.transpose(ax.lines[0].get_data_3d()),
                    traj[['x', 'y', 'z']].values)
        self._check_mpp(plots.scatter3d, get_coords, ndim=3)

    def test_ptraj_mpp(self):
        def get_coords(ax, traj):
            return (np.concatenate([l.get_xydata() for l in ax.lines]),
                    traj[['x', 'y']].values)
        self._check_mpp(plots.plot_traj, get_coords)

    def test_ptraj3d_mpp(self):
        def get_coords(ax, traj):
            return (np.concatenate([np.transpose(l.get_data_3d())
                                    for l in ax.lines]),
                    traj[['x', 'y', 'z']].values)
        self._check_mpp(plots.plot_traj3d, get_coords, ndim=3)

    def test_ptraj_colorby_frame_mpp(self):
        def get_segments(ax, traj):
            pos = traj[['x', 'y']].values
            return (np.concatenate([c.get_segments() for c in ax.collections]),
                    [pos[[0, 1]], pos[[1, 2]], pos[[3, 4]], pos[[4, 5]]])
        self._check_mpp(plots.plot_traj, get_segments, colorby='frame')

        def get_limits(ax, traj):
            # the y axis is inverted
            return [ax.get_xlim(), ax.get_ylim()], [(50, 120), (82, 20)]
        self._check_mpp(plots.plot_traj, get_limits, colorby='frame')

    def test_ptraj_superimpose_mpp(self):
        def get_extent(ax, traj):
            return ax.images[0].get_extent(), [-0.5, 199.5, -0.5, 99.5]
        self._check_mpp(plots.plot_traj, get_extent,
                        superimpose=np.zeros((100, 200)))

    def test_ptraj_label_mpp(self):
        def get_coords(ax, traj):
            return ([t.get_position() for t in ax.texts],
                    traj.loc[traj['frame'] == 0, ['x', 'y']].values)
        self._check_mpp(plots.plot_traj, get_coords, label=True)

    def test_ptraj3d_label_mpp(self):
        def get_coords(ax, traj):
            return ([t.get_position_3d() for t in ax.texts],
                    traj.loc[traj['frame'] == 0, ['x', 'y', 'z']].values)
        self._check_mpp(plots.plot_traj3d, get_coords, ndim=3, label=True)

    def test_annotate(self):
        suppress_plotting()
        f = DataFrame({'x': [0, 1], 'y': [0, 1], 'frame': [0, 0],
                      'mass': [10, 20]})
        frame = np.random.randint(0, 255, (5, 5))

        # Basic usage
        plots.annotate(f, frame)
        plots.annotate(f, frame, color='r')

        # Coloring by threshold
        plots.annotate(f, frame, split_category='mass',
                       split_thresh=15, color=['r', 'g'])
        plots.annotate(f, frame, split_category='mass',
                       split_thresh=[15], color=['r', 'g'])
        plots.annotate(f, frame, split_category='mass',
                       split_thresh=[15, 25], color=['r', 'g', 'b'])

        # Check that bad parameters raise an error.

        # Too many colors
        bad_call = lambda: plots.annotate(
            f, frame, split_category='mass', split_thresh=15, color=['r', 'g', 'b'])
        self.assertRaises(ValueError, bad_call)

        # Not enough colors
        bad_call = lambda: plots.annotate(
            f, frame, split_category='mass', split_thresh=15, color=['r'])
        self.assertRaises(ValueError, bad_call)
        bad_call = lambda: plots.annotate(
            f, frame, split_category='mass', split_thresh=15, color='r')
        self.assertRaises(ValueError, bad_call)

        # Nonexistent column name for split_category
        bad_call = lambda: plots.annotate(
            f, frame, split_category='not a column', split_thresh=15, color='r')
        self.assertRaises(ValueError, bad_call)

        # 3D image
        bad_call = lambda: plots.annotate(f, frame[np.newaxis, :, :])
        self.assertRaises(ValueError, bad_call)

    def test_annotate3d(self):
        _skip_if_no_pims()
        suppress_plotting()
        f = DataFrame({'x': [0, 1], 'y': [0, 1], 'z': [0, 1], 'frame': [0, 0],
                      'mass': [10, 20]})
        frame = np.random.randint(0, 255, (5, 5, 5))

        plots.annotate3d(f, frame)
        plots.annotate3d(f, frame, color='r')

        # 2D image
        bad_call = lambda: plots.annotate3d(f, frame[0])
        self.assertRaises(ValueError, bad_call)

        # Rest of the functionality is covered by annotate tests

    def test_fit_powerlaw(self):
        # smoke test
        suppress_plotting()
        em = Series([1, 2, 3], index=[1, 2, 3])
        fit_powerlaw(em)
        fit_powerlaw(em, plot=False)

    def test_subpx_bias(self):
        # smoke_test
        suppress_plotting()
        plots.subpx_bias(self.sparse)


if __name__ == '__main__':
    import unittest
    unittest.main()
