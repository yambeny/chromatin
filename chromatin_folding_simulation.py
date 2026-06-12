"""
Boltzmann-Weighted Self-Avoiding Walk (SAW) on a 3D Cubic Lattice
=================================================================

This script implements a kinetic chain-growth simulation of self-avoiding
polymers on a 3D cubic lattice with Boltzmann-weighted move selection,
followed by Monte Carlo equilibration and comprehensive structural analysis.

The code was used to produce all results in the accompanying paper.

The code was written by me before the heavy usage of AI was common, but Claude Code was used to improve the annotation and readability of the code.

Data used in the paper is under the folder: data_used_in_paper
The plotting functions already use the correct paths for each dimension

To regenerate all paper plots, call regenerate_all_paper_plots() at the bottom of this file.
To run a simulation, call run_simulation(length, W, samples) at the bottom of this file.
By setting spectral=True you turn on crosslinking and the subsequent spectral analysis section.
To get correct scaling behavior, you will need around N=10,000 and at least 30 samples, which will take a long time (especially the spectral dimension part).
The output folder will be in the current directory with all the relevant plots and files.


For the plots in the paper, the plots are plotted from the saved from data_used_in_paper folder.
For d_s, d_l and MSD calculations, the averaged eigenvalues and distances were used.
The plotting of the LD dynamics used the processed MSD data from the LD simulations as described in the paper.

Overview
--------
1. **Chain growth** (`SAWiterative`): Iterative depth-first search on a cubic
   lattice. At each step, the 6 nearest-neighbor moves are scored by their
   local van der Waals energy and reordered via Boltzmann weights exp(W * E).
   W = 0 gives a standard SAW; W > 0 favors compact (collapsed) conformations.

2. **MC equilibration** (`mc_equilibrate`, `mc_equilibrate_collapsed`):
   After growth, the chain is relaxed via pivot moves and corner flips
   (good for W ~ 0) or Rosenbluth tail regrowth (good for collapsed W > 0).

3. **Structural analysis** (per-sample, then ensemble-averaged):
   - Radius of gyration Rg(n) and Flory exponent nu
   - Fractal dimension d_f via four methods:
       * End-to-end distance R(n) subchain scaling
       * Radius of gyration Rg(n) subchain scaling
       * 3D box counting
       * Contact probability P(s) ~ s^(-3/d_f)
   - Spectral dimension d_s from Kirchhoff eigenvalue density of states
   - Chemical/topological dimension d_min via BFS mean distance
   - Time-dependent MSD (thermal + active dipole/monopole Rouse modes)

4. **Plotting**: Publication-quality figures for each observable.

Key Parameters
--------------
W : float
    Boltzmann attraction weight. W = 0 is a pure SAW (nu ~ 0.588).
    W > 0 biases toward collapsed conformations (d_f ~ 3 at high W).
    W ~ 0.45 gives the theta temperature d_f ~ 2
    W ~ 4.2 gives d_f ~ 2.77 (crumpled globule / chromatin-like).
length : int
    Number of monomers in the polymer chain.
samples : int
    Number of independent chain configurations to generate and average
    (hardcoded to 100 inside `radiusavg`).
"""

# ── Standard library ──────────────────────────────────────────────────────
import os
import sys
import json
import math
import time
import random
import heapq
from collections import deque, Counter, defaultdict
from datetime import datetime
from pathlib import Path

# ── Numerics ──────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix
from scipy import stats
from scipy.stats import pearsonr, linregress
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.spatial.distance import pdist, squareform

# ── Plotting ──────────────────────────────────────────────────────────────
import pylab
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.animation as animation
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import seaborn as sns

# ── Graph / clustering ────────────────────────────────────────────────────
import networkx as nx
import community as community_louvain
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans

# ── Interactive 3D HTML visualization ─────────────────────────────────────
import pyecharts.options as opts
from pyecharts.charts import Line3D, Timeline, Scatter3D, Grid

# ── Physical units ────────────────────────────────────────────────────────
from pint import UnitRegistry

#from bayes_opt import BayesianOptimization  # optional: W optimization

ureg = UnitRegistry()
Q_ = ureg.Quantity
plt.ioff()  # batch mode: figures saved to disk, not displayed interactively

# ── Global output directory (set by radiusavg at run start) ──────────────
OUTPUT_DIR = None

# ── MC equilibration switch ──────────────────────────────────────────────
# Set USE_MC = False to skip all MC equilibration and use the raw 
# configuration directly.  This is relevant to get the equilibrium Flory exponent,
# but since we don't seek equilibrium in the collapsed state,
# there is no need to use it.
USE_MC = False  # set True when equilibration is desired (not needed for W > 0 collapsed states)

# ── Spectral analysis switch ────────────────────────────────────────────
# Set USE_SPECTRAL = True to compute spectral dimension d_s, chemical
# distance d_min, and MSD from the Kirchhoff eigenvalue spectrum per sample.
# This is expensive (eigenvalue decomposition + BFS on each config).
USE_SPECTRAL = False

def _setup_output_dir(length=None, W=None, samples=None):
    """Create a descriptive output directory and return its path."""
    global OUTPUT_DIR
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if length is not None and W is not None:
        folder = f"N{length}_W{W}_S{samples}_{timestamp}"
    else:
        folder = f"df_analysis_{timestamp}"
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR

def _pub_style():
    """Apply publication-quality matplotlib defaults."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 14,
        'axes.labelsize': 18,
        'axes.titlesize': 18,
        'legend.fontsize': 13,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.minor.size': 3,
        'ytick.minor.size': 3,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'axes.linewidth': 1.2,
        'lines.linewidth': 2,
        'lines.markersize': 8,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })







# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CROSSLINKS & CONNECTIVITY GRAPH                                       ║
# ║  Build the graph Laplacian (Kirchhoff matrix) for spectral analysis.   ║
# ║  Backbone bonds are automatic; crosslinks add spatial short-circuits.  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class Node:
    """Lattice monomer node for the connectivity graph.

    Stores 3D coordinates, backbone index, and a list of crosslinked
    neighbours. Used to build the graph Laplacian (Kirchhoff matrix)
    for spectral dimension and MSD calculations.

    Attributes
    ----------
    x, y, z : int
        Lattice coordinates of the monomer.
    index : int
        Position along the polymer backbone (0-based).
    connectivity : list of dict
        Each dict has keys 'x', 'y', 'z', 'index' for a connected neighbour.
    """

    def __init__(self, x, y, z, index):
        self.x = x
        self.y = y
        self.z = z
        self.index = index
        self.connectivity = []

    def add_crosslink(self, other_node):
        """Add a bidirectional crosslink between self and other_node (skips duplicates)."""
        if other_node.index not in [node['index'] for node in self.connectivity]:
            self.connectivity.append({
                "x": other_node.x,
                "y": other_node.y,
                "z": other_node.z,
                "index": other_node.index
            })

        if self.index not in [node['index'] for node in other_node.connectivity]:
            other_node.connectivity.append({
                "x": self.x,
                "y": self.y,
                "z": self.z,
                "index": self.index
            })

    def __repr__(self):
        return f"Node(index={self.index}, coords=({self.x}, {self.y}, {self.z}), connectivity={self.connectivity})"


def connectivity_generator(path):
    """Convert a polymer path to a list of Node objects.

    Parameters
    ----------
    path : list of (int, int, int)
        Ordered lattice coordinates of each monomer.

    Returns
    -------
    list of Node
        Nodes indexed 0..len(path)-1, with empty connectivity lists.
    """
    nodepath = []
    for i in range(len(path)):
        node = Node(path[i][0], path[i][1], path[i][2],i)
        nodepath.append(node)
    return nodepath


def create_connectivity_matrix(nodes):
    """Build the graph Laplacian (Kirchhoff matrix) for the polymer.

    Automatically adds backbone bonds (i <-> i+1) and any existing
    crosslinks. Diagonal = degree of node, off-diagonal = -1 for connections.

    Parameters
    ----------
    nodes : list of Node
        Polymer nodes with connectivity lists.

    Returns
    -------
    np.ndarray
        N x N integer graph Laplacian.
    """
    num_nodes = len(nodes)
    # Initialize an N x N matrix with zeros
    matrix = np.zeros((num_nodes, num_nodes), dtype=int)

    for i, node in enumerate(nodes):
#
        # Add neighboring nodes as automatic connections (skip for edges)
        if i > 0:  # Connect to previous node if not at the start  # relevant to use if working on linear chaing
            prev_node = nodes[i - 1]                                # if not manually make the connections
            node.add_crosslink(prev_node)
        if i < num_nodes - 1:  # Connect to next node if not at the end
            next_node = nodes[i + 1]
            node.add_crosslink(next_node)

        # Fill in the matrix based on updated connectivity list
        for connection in node.connectivity:
            j = connection['index']
            # Set off-diagonal entries to -1 for crosslinks
            matrix[i][j] = -1
            matrix[j][i] = -1  # Ensure symmetry

        # Set the diagonal entry to the degree of the node (number of connections)
        matrix[i][i] = len(node.connectivity)
   # print(matrix)

    return matrix


def random_connectivity_generator(conlist,path_set,index_list,matrix):
    """Add random spatial crosslinks to selected polymer nodes.

    For each index in index_list, finds lattice-adjacent monomers not
    already connected and randomly creates one crosslink per node.
    Limits each node to at most 3 total connections.
    Mutates conlist and matrix in place.

    Parameters
    ----------
    conlist : list of Node
        Polymer nodes with existing connectivity.
    path_set : set of (int, int, int)
        All occupied lattice sites for fast neighbour lookup.
    index_list : list of int
        Backbone indices selected for crosslinking.
    matrix : np.ndarray
        Graph Laplacian, updated in place.
    """
    counter = 0
    while counter < len(index_list): # iterate on every index chosen to crosslink
        index = index_list[counter] # what N is it on the polymer
        neighbours_list = [] # list of applicable neighbours
        node = conlist[index] # find the node
        if len(node.connectivity) > 2:
            if counter < len(conlist):
                index_list.append((counter + 1))  # not the best handling method, checks only if current node connectivity is >2
            else: # another check is done later on
                index_list.append((counter - 1))
            counter += 1
            continue
        x, y, z = node.x, node.y, node.z
        if (x+1,y,z) in path_set: # if neighbour on left etc check in set cus its faster
            neighbours_list.append((x+1,y,z)) # if its there add it to the potential crosslink list
        if (x-1,y,z) in path_set:
            neighbours_list.append((x-1,y,z))
        if (x,y+1,z) in path_set:
            neighbours_list.append((x,y+1,z))
        if (x,y-1,z) in path_set:
            neighbours_list.append((x,y-1,z))
        if (x,y,z+1) in path_set:
            neighbours_list.append((x,y,z+1))
        if (x,y,z-1) in path_set:
            neighbours_list.append((x,y,z-1))
        current_node_conlist = node.connectivity # eliminate existing crosslinks from linking potential
        for j in range(len(current_node_conlist)):
            curr_node = current_node_conlist[j]
            a, b, c = curr_node['x'], curr_node['y'], curr_node['z']
            if (a, b, c) in neighbours_list:
                neighbours_list.remove((a, b, c)) # crosslink eliminator
        if len(neighbours_list) == 0: # if for some reason no neighbours (polymer that only goes in one direc for example)
            if counter < len(conlist):
                index_list.append((counter+1)) # should handle 99% of extreme cases other than i+1 existing as well
            else:
                index_list.append((counter - 1))
            counter += 1
            continue
        copy_neighbours_list = neighbours_list.copy()
        for k in range(len(neighbours_list)):
            test_node = neighbours_list[k]
            aa, bb, cc = test_node[0], test_node[1], test_node[2]
            target_node = next(
                (node for node in conlist if
                 node.x == aa and node.y == bb and node.z == cc),
                None
            )
            if len(target_node.connectivity) > 2:
                copy_neighbours_list.remove((aa, bb, cc))
        neighbours_list = copy_neighbours_list
        if len(neighbours_list) == 0:
            all_indices = set(range(len(conlist)))
            filtered_indices = sorted(all_indices - set(index_list))
            random_index = random.choice(filtered_indices)
            index_list.append(random_index)
            counter += 1
            continue
        connection = random.choice(neighbours_list) # randomly choose from available neighbours a crosslink
        target_node = next(
            (node for node in conlist if node.x == connection[0] and node.y == connection[1] and node.z == connection[2]),
            None
        ) # find the node i want from the list
        if matrix[node.index][target_node.index] == -1 or matrix[target_node.index][node.index] == -1:
            counter += 1
            continue  # sometimes it would add nodes more times than necessary to the matrix so this fixed it
        else:  # continue shouldnt really be used but another number should be added to index list and then continue, since the chance is so small for links this shouldn't be an actual problem
            matrix[node.index][node.index] += 1 # add num of connections to the matrix (diagonal)
            matrix[target_node.index][target_node.index] += 1
            matrix[node.index][target_node.index] -= 1 # add connection in the correct index
            matrix[target_node.index][node.index] -= 1
            node.add_crosslink(target_node) # add to connectivity list of the nodes
            counter += 1



def random_connectivity_generator_all(conlist,path_set,index_list,matrix):
    """Add crosslinks to ALL spatial neighbours for selected nodes (unused variant).

    This was used to test the spectral dimension of 3D and 2D objects, for example plane, cube etc
    """
    for i in range(len(index_list)): # iterate on every index chosen to crosslink
        index = index_list[i] # what N is it on the polymer
        neighbours_list = [] # list of applicable neighbours
        node = conlist[index] # find the node
        x, y, z = node.x, node.y, node.z
        if (x+1,y,z) in path_set: # if neighbour on left etc check in set cus its faster
            neighbours_list.append((x+1,y,z)) # if its there add it to the potential crosslink list
        if (x-1,y,z) in path_set:
            neighbours_list.append((x-1,y,z))
        if (x,y+1,z) in path_set:
            neighbours_list.append((x,y+1,z))
        if (x,y-1,z) in path_set:
            neighbours_list.append((x,y-1,z))
        if (x,y,z+1) in path_set:
            neighbours_list.append((x,y,z+1))
        if (x,y,z-1) in path_set:
            neighbours_list.append((x,y,z-1))
        current_node_conlist = node.connectivity # eliminate existing crosslinks from linking potential
        for j in range(len(current_node_conlist)):
            curr_node = current_node_conlist[j]
            a, b, c = curr_node['x'], curr_node['y'], curr_node['z']
            if (a, b, c) in neighbours_list:
                neighbours_list.remove((a, b, c)) # crosslink eliminator
            if len(neighbours_list) == 0: # if for some reason no neighbours (polymer that only goes in one direc for example)
                continue
        for connection in neighbours_list:
            target_node = next(
                (node for node in conlist if node.x == connection[0] and node.y == connection[1] and node.z == connection[2]),
                None
             ) # not sure whats going on here all i know is that it finds my node from the list
            matrix[node.index][node.index] += 1 # add num of connections to the matrix (diagonal)
            matrix[target_node.index][target_node.index] += 1
            matrix[node.index][target_node.index] -= 1 # add connection in the correct index
            matrix[target_node.index][node.index] -= 1
            node.add_crosslink(target_node) # add to connectivity list of the nodes





def matrix_export_for_sadhana(conlist):
    """Export connectivity list for the LD"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"path_connectivity{timestamp}.txt"
    if OUTPUT_DIR:
        file_name = os.path.join(OUTPUT_DIR, file_name)
    with open(file_name, 'w') as file:
        for node in conlist:
            for connection in range(len(node.connectivity)):
                con = node.connectivity[connection]
                index = con["index"]
                file.write(f"{index} ")
            file.write(f"\n")
            # Print the full path to the exported file
    export_path = os.path.abspath(file_name)


def export_connectivity_matrix(connectivity_matrix, filename):
    """
    Export the connectivity matrix to a text file.
    """
    if OUTPUT_DIR and not os.path.dirname(filename):
        filename = os.path.join(OUTPUT_DIR, filename)
    np.savetxt(filename, connectivity_matrix, fmt='%d', delimiter=' ')


def import_connectivity_matrix(filename):
    """
    Import the connectivity matrix from a text file.
    """
    return np.loadtxt(filename, dtype=int, delimiter=' ')


def export_conlist(conlist, filename):
    """
    Export conlist to a text file, storing connectivity as a JSON string.
    """
    with open(filename, 'w') as file:
        for node in conlist:
            # Convert connectivity list of dicts to JSON format
            conn_json = json.dumps(node.connectivity)
            file.write(f"{node.index} {node.x} {node.y} {node.z} {conn_json}\n")


def import_conlist(filename):
    """
    Import conlist from a text file, parsing JSON connectivity data correctly.
    """
    conlist = []
    with open(filename, 'r') as file:
        for line in file:
            parts = line.strip().split(maxsplit=4)  # Only split first 4 times
            if len(parts) < 4:
                continue  # Skip malformed lines

            index, x, y, z = map(int, parts[:4])
            node = Node(x, y, z, int(index))

            if len(parts) > 4:
                try:
                    node.connectivity = json.loads(parts[4])  # Convert back from JSON
                except json.JSONDecodeError:
                    print(f"Warning: Invalid JSON connectivity data for node {index}")
                    node.connectivity = []

            conlist.append(node)

    return conlist

def export_eigenvalues(eigenvalues, filename):
    """
    Export a list of eigenvalues with full precision.
    """
    if OUTPUT_DIR and not os.path.dirname(filename):
        filename = os.path.join(OUTPUT_DIR, filename)
    np.savetxt(filename, eigenvalues, fmt='%.10e')  # Scientific notation, 18 decimal places

def import_eigenvalues(filename):
    """Load eigenvalues from a text file, returning real parts only."""
    data = np.loadtxt(filename, dtype=np.complex128)  # Load as complex
    return data.real.tolist()  # Keep only the real part


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  EIGENVALUE ANALYSIS & UTILITY FUNCTIONS                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def calculate_eigenvalues_and_eigenvectors(matrix):
    """Compute eigenvalues and eigenvectors of the graph Laplacian.

    Uses np.linalg.eigh (symmetric solver). The eigenvalue spectrum
    determines the spectral dimension d_s via the density of states.

    Parameters
    ----------
    matrix : np.ndarray
        N x N symmetric graph Laplacian (Kirchhoff matrix).

    Returns
    -------
    eigenvalues, eigenvectors : np.ndarray
        Note: eigenvectors may have numerical issues -- use with caution.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix) # changed from eig to eigh
    return eigenvalues, eigenvectors


def sort_eigenvalues(eigenvalues):
    """Sort eigenvalues in ascending order."""
    return np.sort(eigenvalues)

def list_averager(dslist):
    """Compute element-wise average across multiple equal-length lists.

    Used to average observables (eigenvalues, MSD, box counts, contacts)
    across independent simulation samples.

    Parameters
    ----------
    dslist : list of list
        Each sublist is one sample's data; all must have the same length.

    Returns
    -------
    list of float
        Element-wise mean.
    """
    eigenvalues_average = []
    for i in range(len(dslist[0])):  # Iterate over the length of the first sublist
        total = 0
        for j in range(len(dslist)):  # Iterate over all sublists
            total += dslist[j][i]  # Add the value at the same index (i) in each sublist
        average = total / len(dslist)  # Calculate the average
        eigenvalues_average.append(average)  # Append to the result
    return eigenvalues_average


def calculate_pearson_correlation(x, y, slope, intercept):
    """Pearson r between observed y and linear-fit prediction (unused)."""
    # Calculate the predicted y-values from the fit
    y_pred = slope * x + intercept
    # Calculate the Pearson correlation coefficient
    pearson_corr, _ = scipy.stats.pearsonr(y, y_pred)
    return pearson_corr




# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MSD FITTING HELPERS                                                   ║
# ║  Find the best linear region in log-log MSD data to extract the        ║
# ║  anomalous diffusion exponent and spectral dimension.                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def diffusion_to_ds(exp):
    """Convert MSD diffusion exponent alpha to spectral dimension: d_s = 2(1 - alpha)."""
    ds = 2 * (1 - exp)
    return ds

def std_diff_calc(dds, best_std):
    """Check if d_s deviation is within 2-sigma: returns dds - 2*best_std."""
    return dds - 2 * best_std

def msd_linear_area_finder(log_subset_times, log_subset_means,ds):
    """Find the linear sub-region of log-log MSD consistent with a target d_s.

    Iteratively trims the start or end of the data window to minimise
    |d_s_fitted - d_s_target|, stopping when deviation < 2 * std_err.
    Probably not the best way to do this but I used it to find the inital valid range

    Parameters
    ----------
    log_subset_times : array
        log10(time) values.
    log_subset_means : array
        log10(MSD) values.
    ds : float
        Target spectral dimension for guiding the fit.

    Returns
    -------
    slope, intercept, r_value, std_err, start_idx, end_idx
    """
    best_slope, best_intercept, best_r_value, _, best_std_err = linregress(log_subset_times, log_subset_means)
    start_idx = 0
    end_idx = len(log_subset_times) - 1
    diffusion_exp = 2 * (1 - best_slope)
    dds = abs(diffusion_exp - ds)
    test = std_diff_calc(dds, best_std_err)
    if dds - best_std_err < 0:
        return best_slope, best_intercept, best_r_value, best_std_err, start_idx, end_idx
    while end_idx - start_idx > 2 and dds > 2*best_std_err:
    #while end_idx - start_idx > 2 and dds > 0.08:
        new_start = start_idx + 1
        new_slope, new_intercept, new_r_value, _, new_std_err = linregress(log_subset_times[new_start:end_idx], log_subset_means[new_start:end_idx])
        new_dds = abs(diffusion_to_ds(new_slope) - ds)
        if new_dds < dds:
            best_slope = new_slope
            start_idx = new_start
            dds = new_dds
            best_slope, best_intercept, best_r_value, best_std_err = new_slope, new_intercept, new_r_value, new_std_err
            diffusion_exp_test = 2 * (1 - best_slope)
            test = std_diff_calc(dds, best_std_err)
            if dds - best_std_err < 0:
                break
        else:
            new_end = end_idx - 1
            new_slope, new_intercept, new_r_value, _, new_std_err = linregress(log_subset_times[start_idx:new_end],
                                                                   log_subset_means[start_idx:new_end])
            new_dds = abs(diffusion_to_ds(new_slope) - ds)
            if 1 == 1:
                end_idx = new_end
                best_slope = new_slope
                dds = new_dds
                best_slope, best_intercept, best_r_value, best_std_err = new_slope, new_intercept, new_r_value, new_std_err
                test = std_diff_calc(dds, best_std_err)
                if dds - best_std_err < 0:
                    break

    return best_slope, best_intercept, best_r_value, best_std_err, start_idx, end_idx



def msd_linear_area_finder_all(log_subset_times, log_subset_means,ds):
    """Variant of msd_linear_area_finder with a hard-coded dds threshold of 0.08."""
    best_slope, best_intercept, best_r_value, _, best_std_err = linregress(log_subset_times, log_subset_means)
    start_idx = 0
    end_idx = len(log_subset_times) - 1
    diffusion_exp = 2 * (1 - best_slope)
    dds = abs(diffusion_exp - ds)
    test = std_diff_calc(dds, best_std_err)
    if dds - best_std_err < 0:
        return best_slope, best_intercept, best_r_value, best_std_err, start_idx, end_idx
    #while end_idx - start_idx > 2 and dds > 2*best_std_err:
    while end_idx - start_idx > 2 and dds > 0.08:
        new_start = start_idx + 1
        new_slope, new_intercept, new_r_value, _, new_std_err = linregress(log_subset_times[new_start:end_idx], log_subset_means[new_start:end_idx])
        new_dds = abs(diffusion_to_ds(new_slope) - ds)
        if new_dds < dds:
            best_slope = new_slope
            start_idx = new_start
            dds = new_dds
            best_slope, best_intercept, best_r_value, best_std_err = new_slope, new_intercept, new_r_value, new_std_err
            diffusion_exp_test = 2 * (1 - best_slope)
            test = std_diff_calc(dds, best_std_err)
            if dds - best_std_err < 0:
                break
        else:
            new_end = end_idx - 1
            new_slope, new_intercept, new_r_value, _, new_std_err = linregress(log_subset_times[start_idx:new_end],
                                                                   log_subset_means[start_idx:new_end])
            new_dds = abs(diffusion_to_ds(new_slope) - ds)
            if 1 == 1:
                end_idx = new_end
                best_slope = new_slope
                dds = new_dds
                best_slope, best_intercept, best_r_value, best_std_err = new_slope, new_intercept, new_r_value, new_std_err
                test = std_diff_calc(dds, best_std_err)
                if dds - best_std_err < 0:
                    break

    return best_slope, best_intercept, best_r_value, best_std_err, start_idx, end_idx

def find_linear_region(freqs, dos, window_size,fitting_r_value):
    """Find the most linear region in log-log density-of-states data via sliding window.

    The slope of the best-fit region gives the spectral dimension d_s.

    Parameters
    ----------
    freqs : array
        Eigenfrequencies (sqrt of eigenvalues).
    dos : array
        Integrated density of states G(omega).
    window_size : int
        Sliding window size (number of points).
    fitting_r_value : float
        R^2 early-stop threshold.

    Returns
    -------
    start, end, best_slope, r_value, std_err, intercept
    """
    log_freqs = np.log10(freqs)
    log_dos = np.log10(dos)

    best_r2 = -np.inf
    best_range = None
    best_slope = None

    for i in range(len(log_freqs) - window_size):
        x_window = log_freqs[i: i + window_size]
        y_window = log_dos[i: i + window_size]

        slope, intercept, r_value, _, std_err = linregress(x_window, y_window)
        r2 = r_value ** 2  # Goodness of fit

        if r2 > best_r2:
            best_r2 = r2
            best_range = (i, i + window_size)
            best_slope = slope
        if r2 >= fitting_r_value:
            break

    # Highlight detected linear region
    if best_range:
        start, end = best_range
        return start, end, best_slope, r_value, std_err, intercept


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHYSICAL CONSTANTS & MSD PREFACTORS                                   ║
# ║  Compute relaxation times and force prefactors for the active           ║
# ║  chromatin Rouse model using pint physical units.                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def tau_zero_calc(lp):
    """Compute fundamental relaxation time tau_0 for a chromatin fiber.

    tau_0 = friction / spring_constant, where:
      spring = 90 * kB * T / lp^2
      friction = 3 * pi * eta * lp / ln(lp / b)
    Physical constants: eta = 0.3 Pa*s, b = 30 nm (Kuhn length), T = 293.15 K.

    Parameters
    ----------
    lp : pint.Quantity
        Persistence length (length units, typically nm).

    Returns
    -------
    tau_zero : pint.Quantity [seconds]
        Fundamental relaxation timescale.
    coeff : pint.Quantity [Pa*s*nm]
        Friction coefficient.
    """
    viscosity = Q_(0.3, 'pascal*second')
    b = Q_(30, 'nanometer')
    kB = Q_(1.38*10**(-23), 'joule/kelvin')
    T = Q_(293.15, 'kelvin')

    #m_omega_squared = 3*kB*T/(2.27*(lp**2)) # old definition
    #m_omega_squared = 90*kB*T/(16*lp**2) # new definition from
    m_omega_squared = 90*kB*T/(lp**2) # new definition from
    #coeff = 3*np.pi*viscosity*lp/(np.log(2*lp/b)) # old definition where kuhn = 2lp
    coeff = 3*np.pi*viscosity*lp/(np.log(lp/b))
    tau_zero = coeff/m_omega_squared
    #print(tau_zero.to('second'))
    return tau_zero.to('second'), coeff.to('pascal*second*nanometer')



def monopole_coeff(tau_zero,coeff):
    """Monopole active-force MSD prefactor in um^2.

    Formula: 2 * phi * f0^2 * p * (1-p) * tau0^2 / friction^2
    with phi=0.4, f0=10 pN, p=0.5.
    """
    phi = Q_(0.4, ureg.dimensionless)
    f_zero = Q_(10, 'piconewton')      # Force magnitude
    p = Q_(0.5, ureg.dimensionless)
    # Choose Dipole or Monopole behavior
    func_sum = 2*phi*(f_zero**2)*p*(1-p)*(tau_zero**2)/(coeff**2)
    #print(func_sum.to('micrometer**2'))
    return func_sum.to('micrometer**2').magnitude


def thermal_coeff(lp):
    """Thermal (Rouse) MSD prefactor: 6 * lp^2 / 90, in um^2."""
    func_sum = 6*lp**2/90
    #print(func_sum.to('micrometer**2'))
    return func_sum.to('micrometer**2').magnitude

def active_dipole_calculation(spring_omega,freq,ds,dl,t,name,force_prefactor, tau_zero):
    """Compute single-mode active MSD contribution at time t.

    Evaluates the analytical Rouse-mode MSD for active (ATP-driven) noise,
    supporting 'Dipole' (frequency-dependent) and 'Monopole' (flat) force spectra.

    Parameters
    ----------
    spring_omega : float
        Lowest eigenfrequency (reference scale for dipole normalization).
    freq : float
        Eigenfrequency of the current Rouse mode.
    ds : float
        Spectral dimension of the polymer network.
    dl : float
        Walk dimension (dl = df / dmin).
    t : float
        Time at which to evaluate the MSD contribution.
    name : str
        'Dipole' or 'Monopole' -- selects active noise model.
    force_prefactor : float
        Active force amplitude coefficient (from monopole_coeff).
    tau_zero : float
        Fundamental relaxation timescale magnitude.

    Returns
    -------
    float
        MSD contribution from this mode under active noise.
    """
    if freq < 1e-10:
        return 0.0
    tau = 0.003  # active correlation time (range 10^-3 to 10)
    normalised_tau = tau / tau_zero #tau/(4.39*10**(-3))
    big_gamma = freq**2
    if name == 'Dipole':
        force_prefactor = force_prefactor*0.5
        force_prefactor *= 2*freq**(2*ds/dl)
    func_sum = force_prefactor
    func_sum = func_sum / (freq**2 * (freq**2 + normalised_tau ** (-1)))
    func_sum = func_sum * (1 + (normalised_tau**(-1)/(freq**2 - normalised_tau**(-1)))*math.exp(-big_gamma*t) -  (freq**2)*math.exp(-t/normalised_tau)/(freq**2 - normalised_tau**(-1)))
  #  print(func_sum)
    return func_sum



# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MSD COMPUTATION & VISUALIZATION                                       ║
# ║  Compute time-dependent MSD from Rouse eigenmodes (thermal + active),  ║
# ║  log-bin the results, fit anomalous diffusion exponents, and plot.     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def time_msd_printing_function(times, sum_arr, bin_count,start_time, end_time,index_omittance,time_start_ds, time_end_ds,ds_grad, color, name,tau_zero,graphing_list,lp,trans, suffix=''):
    """Log-bin MSD data, fit anomalous diffusion exponents, and plot results.

    Performs logarithmic binning of raw MSD vs time data, then fits power-law
    scaling in multiple time regimes:
      - Anomalous subdiffusion regime: extracts exponent nu, computes d_s = 2(1 - nu).
      - Initial/ballistic diffusion regime: fits early-time slope.
      - Translational diffusion regime (optional): fits late-time slope.

    Generates a publication-quality log-log MSD plot with error bars and
    fitted power-law lines. Appends binned data to graphing_list for the
    combined overlay plot.

    Parameters
    ----------
    times : array-like
        Time points at which MSD was evaluated.
    sum_arr : array-like
        MSD values corresponding to times.
    bin_count : int
        Number of logarithmic bins.
    start_time, end_time : float
        Time range for binning.
    index_omittance : int
        Number of initial points to skip (early transient removal).
    time_start_ds, time_end_ds : float
        Time window for anomalous exponent fitting.
    ds_grad : float
        Expected spectral dimension, guides linear-region finder.
    color : str
        Matplotlib color for this MSD curve.
    name : str
        Mode label: 'Thermal', 'Active', 'Monopole', or 'All'.
    tau_zero : float
        Fundamental relaxation timescale.
    graphing_list : list
        Accumulator for (bin_centers, bin_means) across calls.
    lp : pint.Quantity
        Persistence length for unit conversion.
    trans : int
        0 = include late-time translational fit; 1 = initial diffusion only.
    """
    if len(times) == 0:
        print(f"  Skipping {name} MSD plot — no valid data points after filtering.")
        return
    bins = np.logspace(np.log10(times[index_omittance]), np.log10(end_time), bin_count)
    digitized = np.digitize(times[index_omittance:], bins)
    binned_sums = [np.array(sum_arr[index_omittance:])[digitized == i] for i in range(1, len(bins))]
    binned_times = [np.array(times[index_omittance:])[digitized == i] for i in range(1, len(bins))]
    tau_transformation, _ = tau_zero_calc(lp) #2.94*10**(-2) # manually calculated according to model specifications
    tau_transformation = tau_transformation.magnitude
    msd_transformation = 1 # no need to manually transform since the MSD is already in um^2
    bin_means = [np.mean(bin_vals) for bin_vals in binned_sums if len(bin_vals) > 0]
    bin_stds = [np.std(bin_vals) for bin_vals in binned_sums if len(bin_vals) > 0]
    bin_centers = [np.mean(bin_vals) for bin_vals in binned_times if len(bin_vals) > 0]

    # Calculate slope
    valid_bins = np.array(bin_centers) > 0
    log_bin_centers = np.log10(np.array(bin_centers)[valid_bins])
    log_bin_means = np.log10(np.array(bin_means)[valid_bins])
    bin_start = None
    bin_end = None
    bin_start_linear = None
    bin_end_linear = None
    if name == 'Thermal' or name == 'All': # ranges where the MSD is relevant
        linear_beginning = 0.001
        linear_end = 0.1
        ds_start = 10 ** 1
        ds_end = 10 ** 5 # 4
    elif name == 'Active':
        linear_beginning = 0.001
        linear_end = 0.1
        ds_start = None
        ds_end = None
    elif name == 'Monopole':
        linear_beginning = 0.01
        linear_end = 0.1
        ds_start = 50 # 100
        ds_end = 10000 #5000



    # Iterate over bin_centers to find the appropriate indices
    for i, center in enumerate(bin_centers):
        if bin_start_linear is None and center > linear_beginning:
            bin_start_linear = i
        if bin_end_linear is None and center > linear_end:
            bin_end_linear = i
        if name == 'Active':
            continue
        if bin_start is None and center > ds_start:
            bin_start = i
        if bin_end is None and center > ds_end:
            bin_end = i
            break  # Stop once all indices are found
    if name == 'Thermal' or name == 'Monopole' or name == 'All':
        subset_indices = range(bin_start, bin_end)  # Adjust to select bins (e.g., bins 3 to 5)
        subset_times = np.array([bin_centers[i] for i in subset_indices])
        subset_means = np.array([bin_means[i] for i in subset_indices])
        subset_indices_linear = range(bin_start_linear, bin_end_linear)  # Adjust to select bins (e.g., bins 3 to 5)
        subset_times_linear = np.array([bin_centers[i] for i in subset_indices_linear])
        subset_means_linear = np.array([bin_means[i] for i in subset_indices_linear])
    elif name == 'Active':
        subset_indices_linear = range(bin_start_linear, bin_end_linear)  # Adjust to select bins (e.g., bins 3 to 5)
        subset_times_linear = np.array([bin_centers[i] for i in subset_indices_linear])
        subset_means_linear = np.array([bin_means[i] for i in subset_indices_linear])


    # Take the log of the subset data for fitting
    if name == 'Thermal' or name == 'Monopole' or name == 'All':
        log_subset_times = np.log10(subset_times)
        log_subset_means = np.log10(subset_means)
        log_subset_times = np.array([num.real for num in log_subset_times])
        log_subset_means = np.array([num.real for num in log_subset_means])
    log_subset_times_linear = np.log10(subset_times_linear)
    log_subset_means_linear = np.log10(subset_means_linear)

    # Perform a linear fit to the log-log data (calculating the slope)
    time_start_index = None
    time_end_index = None
    if name == 'Thermal' or name == 'Monopole' or name == 'All':
        for i in range(len(bin_centers)):
            if time_start_index is None and bin_centers[i] >= time_start_ds:
                time_start_index = i
            if time_end_index is None and bin_centers[i] >= time_end_ds:
                time_end_index = i + 1
                break

        time_diff = time_end_index - time_start_index
        slope, intercept, pearson, std_residuals, bin_start, bin_end = msd_linear_area_finder(
            np.log10(bin_centers[time_start_index:time_end_index]),
            np.log10(bin_means[time_start_index:time_end_index]),
            ds_grad)
        if trans == 0:  # with translational motion — overrides all names
            start = 16
            end = 42
            start_mono = 23
            end_mono = 47
            if name == 'All':
                start = 18
                end = 45
        else:  # trans == 1, without translational motion
            start = 20
            end = 50
            start_mono = 25
            end_mono = 54
            if name == 'All':
                start = 20
                end = 51
        if name == 'All':
            slope, intercept, pearson, std_residuals, bin_start, bin_end = msd_linear_area_finder_all(
                np.log10(bin_centers[time_start_index:time_end_index]),
                np.log10(bin_means[time_start_index:time_end_index]),
                ds_grad)
            slope, intercept, pearson, _, std_residuals = stats.linregress(np.log10(bin_centers[start:end]), np.log10(bin_means[start:end]))
        trans_start = bin_count - 8
        trans_end = bin_count - 1
        if name == 'Monopole':
            slope, intercept, pearson, _, std_residuals = stats.linregress(np.log10(bin_centers[start_mono:end_mono]), np.log10(bin_means[start_mono:end_mono]))
        time_start_index += bin_start
        time_end_index -= time_diff - bin_end
        ds = 2 * (1 - slope)
        bin_centers = np.array(bin_centers)
    graphing_list.append(bin_centers)
    graphing_list.append(bin_means)
   # slope_linear, intercept_linear = np.polyfit(log_subset_times_linear, log_subset_means_linear, 1)

    slope_linear, intercept_linear, r_value_linear, _, std_err_linear = stats.linregress(log_subset_times_linear, log_subset_means_linear)
    # Plot MSD with error bars
    if name == 'Active':
        name = 'Dipole'
        marker_name = '*'
    if name == 'Thermal':
        marker_name = 'o'
    if name == 'Monopole':
        marker_name = 'x'
    if name == "All":
        marker_name = '^'
    plt.figure(figsize=(6, 6), dpi=600)
    if name != 'All':
        plt.errorbar(
            np.array(bin_centers)*tau_transformation, np.array(bin_means)*msd_transformation, yerr=np.array(bin_stds)*msd_transformation,
            fmt='o', color=color, marker = f'{marker_name}', markersize=6, capsize=5, elinewidth=2, label=f' {name} MSD', zorder=0, linestyle = '-')
    else:
        plt.errorbar(
            np.array(bin_centers)*tau_transformation, np.array(bin_means)*msd_transformation, yerr=np.array(bin_stds)*msd_transformation,
            fmt='o', color=color, marker = f'{marker_name}', markersize=6, capsize=5, elinewidth=2, label=f' Combined MSD', zorder=0, linestyle = '-')


    if name == 'Thermal':
        plt.plot(bin_centers[time_start_index:time_end_index]*tau_transformation,
                 (10 ** (intercept) *msd_transformation* np.array(bin_centers[time_start_index:time_end_index]) ** slope), color='r',
                 label=f'$ν$ = {slope:.3f} ± {std_residuals:.2f}, $R^2$ = {pearson**2:.3f}  ', linewidth=4)
      #  plt.axvspan(time_start_ds, time_end_ds, color='yellow', alpha=0.2, label='Optimal ds Region')
        #plt.plot([], [], ' ', label=f"Pearson correlation = {pearson**2:.3f}")
        plt.title(f'{name} MSD Over Time, $d_s$ = {ds:.3f} ± {2 * std_residuals:.3f}')
        if trans == 0:
            slope_trans, intercept_trans, pearson_trans, _, std_residuals_trans = stats.linregress(np.log10(bin_centers[trans_start:trans_end]), np.log10(bin_means[trans_start:trans_end]))
            plt.plot(bin_centers[trans_start:trans_end] * tau_transformation,
                     (10 ** (intercept_trans) * msd_transformation * np.array(
                         bin_centers[trans_start:trans_end]) ** slope_trans), color='green', linestyle = '--',
                     label=f'Translational diffusion = {slope_trans:.3f} ± {std_residuals_trans:.2f}, $R^2$ = {pearson_trans ** 2:.2f}  ', linewidth=4)




    if name == 'Monopole':
        plt.plot(bin_centers[start_mono:end_mono]*tau_transformation,
                 (10 ** (intercept) *msd_transformation* np.array(bin_centers[start_mono:end_mono]) ** slope), color='r',
                 label=f'$ν$ = {slope:.3f} ± {std_residuals:.2f}, $R^2$ = {pearson**2:.3f}  ', linewidth=4)
      #  plt.axvspan(time_start_ds, time_end_ds, color='yellow', alpha=0.2, label='Optimal ds Region')
        #plt.plot([], [], ' ', label=f"Pearson correlation = {pearson**2:.3f}")
        plt.title(f'{name} MSD Over Time, $d_s$ = {ds:.3f} ± {2 * std_residuals:.2f}')
        if trans == 0:
            slope_trans, intercept_trans, pearson_trans, _, std_residuals_trans = stats.linregress(np.log10(bin_centers[trans_start:trans_end]), np.log10(bin_means[trans_start:trans_end]))
            plt.plot(bin_centers[trans_start:trans_end] * tau_transformation,
                     (10 ** (intercept_trans) * msd_transformation * np.array(
                         bin_centers[trans_start:trans_end]) ** slope_trans), color='green', linestyle = '--',
                     label=f'Translational diffusion = {slope_trans:.3f} ± {std_residuals_trans:.2f}, $R^2$ = {pearson_trans ** 2:.2f}  ', linewidth=4)

    if name == 'All':
        plt.plot(bin_centers[start:end] * tau_transformation,
                 (10 ** (intercept) * msd_transformation * np.array(
                     bin_centers[start:end]) ** slope), color='r',
                 label=f'$ν$ = {slope:.3f} ± {std_residuals:.2f}, $R^2$ = {pearson**2:.3f}', linewidth=4)
        #  plt.axvspan(time_start_ds, time_end_ds, color='yellow', alpha=0.2, label='Optimal ds Region')
        plt.title(f'{name} MSD Over Time, $d_s$ = {ds:.3f} ± {2 * std_residuals:.3f}')
        print(bin_centers[start]*tau_transformation)
        print(bin_centers[end]*tau_transformation)
        if trans == 0:
            slope_trans, intercept_trans, pearson_trans, _, std_residuals_trans = stats.linregress(np.log10(bin_centers[trans_start:trans_end]), np.log10(bin_means[trans_start:trans_end]))
            plt.plot(bin_centers[trans_start:trans_end] * tau_transformation,
                     (10 ** (intercept_trans) * msd_transformation * np.array(
                         bin_centers[trans_start:trans_end]) ** slope_trans), color='green', linestyle = '--',
                     label=f'Translational diffusion = {slope_trans:.3f} ± {std_residuals_trans:.2f}, $R^2$ = {pearson_trans ** 2:.2f}  ', linewidth=4)
    if trans == 1:
        plt.plot(
            subset_times_linear*tau_transformation, (10 ** (intercept_linear)*msd_transformation * (subset_times_linear) ** slope_linear),
            color='green', linewidth=4, label=f'Initial diffusion:={slope_linear:.3f} ± {std_err_linear:.2f} , $R^2$={r_value_linear**2:.2f}'  # <- Added this
        )
        plt.plot(
            0.5*tau_transformation, 1,
            color='green', linewidth=4,)  # <- Added this)
    else:
        if name != 'Monopole':
            plt.plot(
                subset_times_linear * tau_transformation,
                (10 ** (intercept_linear) * msd_transformation * (subset_times_linear) ** slope_linear),
                color='green', linewidth=4,
                label=f'Initial diffusion:={slope_linear:.3f} ± {std_err_linear:.2f} , $R^2$={r_value_linear ** 2:.2f}'
                # <- Added this
            )
            plt.plot(
                0.5 * tau_transformation, 1,
                color='green', linewidth=4, )  # <- Added this)
        else:
            trans_start = 2
            trans_end = 10
            slope_trans, intercept_trans, pearson_trans, _, std_residuals_trans = stats.linregress(np.log10(bin_centers[trans_start:trans_end]), np.log10(bin_means[trans_start:trans_end]))
            plt.plot(bin_centers[trans_start:trans_end] * tau_transformation,
                     (10 ** (intercept_trans) * msd_transformation * np.array(
                         bin_centers[trans_start:trans_end]) ** slope_trans), color='green',
                     label=f'Initial diffusion = {slope_trans:.3f} ± {std_residuals_trans:.2f}, $R^2$ = {pearson_trans ** 2:.3f}  ', linewidth=4)


 #   plt.axvspan(bin_centers[bin_start_linear]*tau_transformation, bin_centers[bin_end_linear]*tau_transformation, color='cyan', alpha=0.2,
  #              label='Starting Slope Region')
    # plt.axvspan(subset_times[bin_start], subset_times[bin_end], color='yellow', alpha=0.2, label='Slope Region')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Time (seconds)', fontsize = 18)
    plt.ylabel('MSD ($µm^2$)', fontsize = 18)
    if name == 'Dipole':
        plt.title(f'Dipole MSD Over Time')

   # plt.grid(False, which="both", linestyle="--", linewidth=0.5)
    plt.grid(False)
    plt.legend()
    if OUTPUT_DIR:
        plt.savefig(os.path.join(OUTPUT_DIR, f'msd_{name.lower()}{suffix}.png'), dpi=300, bbox_inches='tight')
    plt.show()




def print_all_msd(graphing_list,lp, suffix=''):
    """Plot all four MSD curves (Thermal, Dipole, Monopole, Combined) on one log-log figure.

    Parameters
    ----------
    graphing_list : list of array-like
        Contains [thermal_t, thermal_msd, dipole_t, dipole_msd,
        monopole_t, monopole_msd, combined_t, combined_msd].
    lp : pint.Quantity
        Persistence length for time-unit conversion via tau_zero_calc.
    """
    if len(graphing_list) < 8:
        print("  Skipping combined MSD plot -- insufficient data.")
        return
    plt.figure(figsize=(8, 7), dpi=300)
    thermal_centers = np.array(graphing_list[0])
    thermal_means = np.array(graphing_list[1])
    dipole_centers = np.array(graphing_list[2])
    dipole_means = np.array(graphing_list[3])
    monopole_centers = np.array(graphing_list[4])
    monopole_means = np.array(graphing_list[5])
    all_centers = np.array(graphing_list[6])
    all_means = np.array(graphing_list[7])
    tau_transformation, _ = tau_zero_calc(lp) #2.94*10**(-2) # manually calculated according to model specifications
    tau_transformation = tau_transformation.magnitude
    msd_transformation = 1 
    plt.plot(thermal_centers*tau_transformation, thermal_means*msd_transformation, linestyle="-", marker="o", label="Thermal Conditions (ATP-depleted)", color='blue',markersize=6)
    plt.plot(dipole_centers*tau_transformation, dipole_means*msd_transformation, linestyle="-", marker="*", label="Dipole", color='red',markersize=6)
    plt.plot(monopole_centers*tau_transformation, monopole_means*msd_transformation, linestyle="-", marker="x", label="Monopole", color='orange',markersize=6)
    plt.plot(all_centers*tau_transformation, all_means*msd_transformation, linestyle="-", marker="^", label="Active Conditions (ATP-driven)", color='black',markersize=6)
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Time (seconds)')
    plt.ylabel('MSD ($µm^2$)')
    plt.legend(loc = 'lower right')
    plt.tight_layout()
    if OUTPUT_DIR:
        plt.savefig(os.path.join(OUTPUT_DIR, f'msd_combined{suffix}.png'), dpi=300, bbox_inches='tight')
    plt.show()


def _compute_and_plot_msd_curves(eigenlist, trans, ds_grad, dl, time_start_ds, time_end_ds, lp, suffix=''):
    """Compute and plot thermal + active MSD curves for a given eigenvalue spectrum."""
    graphing_list = []
    tau_zero = 1
    bin_count = 80
    newarr = eigenlist[trans:]
    if newarr[0] is None:
        newarr[0] = 0
    end_exponent = 6 if trans == 1 else 7
    start_time_all = 0.01
    end_time_all = 10 ** end_exponent
    start_time = 0.01
    start_time_active = 0.01
    end_time_active = 10 ** end_exponent
    start_time_active_monopole = 0.01
    end_time_active_monopole = 10 ** end_exponent
    end_time = 10 ** end_exponent
    num_steps = 150
    num_steps_all = 150
    times = np.logspace(np.log10(start_time), np.log10(end_time), num=num_steps)
    times_active = np.logspace(np.log10(start_time_active), np.log10(end_time_active), num=num_steps)
    times_active_monopole = np.logspace(np.log10(start_time_active_monopole), np.log10(end_time_active_monopole),
                                        num=num_steps)
    times_all = np.logspace(np.log10(start_time_all), np.log10(end_time_all),
                                        num=num_steps_all)
    dt = np.diff(times)
    dt_active = np.diff(times_active)
    dt_active_monopole = np.diff(times_active_monopole)
    dt_all = np.diff(times_all)

    index_omittance = 0
    N = len(newarr)
    sum_arr = [0] * len(times)
    sum_arr_active = [0] * len(times_active)
    sum_arr_active_monopole = [0] * len(times_active_monopole)
    sum_arr_all = [0] * len(times_all)
    i = 0
    tau_coeff, coeff = tau_zero_calc(lp)
    monopole_prefactor = monopole_coeff(tau_coeff, coeff)
    thermal_prefactor = thermal_coeff(lp)
    for t in range(len(times)):
        summ = 0
        for j in range(len(newarr)):
            omega_sq = newarr[j] * newarr[j]
            if omega_sq < 1e-20:
                summ += thermal_prefactor * times[t]
            else:
                summ += (thermal_prefactor / omega_sq) * (1 - math.exp(-times[t] * omega_sq))
        sum_arr[i] = summ / N
        i += 1
        t += dt
    i = 0
    sum_arr = np.array(sum_arr)
    times = np.array(times)
    mask = sum_arr > 0
    sum_arr = sum_arr[mask]
    times = times[mask]
    for t in range(len(times_active)):
        summ_active = 0
        for j in range(len(newarr)):
            summ_active += active_dipole_calculation(newarr[0], newarr[j], ds_grad, dl, times_active[t], 'Dipole',monopole_prefactor,tau_coeff.magnitude)
        sum_arr_active[i] = summ_active / N
        i += 1
        t += dt_active
    i = 0
    sum_arr_active = np.array(sum_arr_active)
    times_active = np.array(times_active)
    mask = sum_arr_active > 0
    sum_arr_active = sum_arr_active[mask]
    times_active = times_active[mask]
    for t in range(len(times_active_monopole)):
        summ_active_monopole = 0
        for j in range(len(newarr)):
            summ_active_monopole += active_dipole_calculation(newarr[0], newarr[j], ds_grad, dl,
                                                              times_active_monopole[t], 'Monopole',monopole_prefactor,tau_coeff.magnitude)
        sum_arr_active_monopole[i] = summ_active_monopole / N
        i += 1
        t += dt_active_monopole
    sum_arr_active_monopole = np.array(sum_arr_active_monopole)
    times_active_monopole = np.array(times_active_monopole)
    mask = sum_arr_active_monopole > 0
    sum_arr_active_monopole = sum_arr_active_monopole[mask]
    times_active_monopole = times_active_monopole[mask]
    i = 0
    for t in range(len(times_all)):
        summ_all = 0
        for j in range(len(newarr)):
            summ_all += active_dipole_calculation(newarr[0], newarr[j], ds_grad, dl,
                                                              times_all[t], 'Monopole',monopole_prefactor,tau_coeff.magnitude)
            summ_all += active_dipole_calculation(newarr[0], newarr[j], ds_grad, dl,
                                                              times_all[t], 'Dipole',monopole_prefactor,tau_coeff.magnitude)
            omega_sq = newarr[j] * newarr[j]
            if omega_sq < 1e-20:
                summ_all += thermal_prefactor * times_all[t]
            else:
                summ_all += (thermal_prefactor / omega_sq) * (1 - math.exp(-times_all[t] * omega_sq))
        sum_arr_all[i] = summ_all / N
        i += 1
        t += dt_all

    sum_arr_all = np.array(sum_arr_all)
    times_all = np.array(times_all)
    mask = sum_arr_all > 0
    sum_arr_all = sum_arr_all[mask]
    times_all = times_all[mask]

    time_msd_printing_function(times, sum_arr, bin_count, start_time, end_time, index_omittance, time_start_ds,
                               1000, ds_grad, 'blue', 'Thermal', tau_zero,graphing_list,lp,trans, suffix)
    time_msd_printing_function(times_active, sum_arr_active, bin_count, start_time, end_time_active,
                               index_omittance,
                               time_start_ds,
                               time_end_ds, ds_grad, 'red', 'Active', tau_zero,graphing_list,lp,trans, suffix)
    time_msd_printing_function(times_active_monopole, sum_arr_active_monopole, bin_count, start_time,
                               end_time_active_monopole, index_omittance, 10,
                               10000, ds_grad, 'orange', 'Monopole', tau_zero,graphing_list,lp,trans, suffix)
    time_msd_printing_function(times_all, sum_arr_all, bin_count, start_time_all,
                               end_time_all, index_omittance, 10,
                               10000, ds_grad, 'black', 'All', tau_zero,graphing_list,lp,trans, suffix)
    print_all_msd(graphing_list,lp, suffix)


def time_msd(eigenlist,percent,samples,msdlist,ds_grad,time_start_ds, time_end_ds,dl):
    """Accumulate eigenfrequency samples and compute/plot thermal + active MSD curves.

    Collects eigenvalue spectra from multiple polymer samples. When all samples
    are gathered, averages the spectra, then computes four MSD curves:
      - Thermal (Rouse): sum_j (1/omega_j^2)(1 - exp(-omega_j^2 * t))
      - Dipole active: frequency-dependent active noise contribution
      - Monopole active: flat-spectrum active noise contribution
      - Combined: weighted Monopole + Dipole + Thermal

    Delegates visualization and power-law fitting to time_msd_printing_function.

    Parameters
    ----------
    eigenlist : array-like
        Eigenvalues of the Kirchhoff matrix for one polymer sample.
    percent : float
        Fraction of eigenvalues to retain.
    samples : int
        Number of samples to accumulate before computing.
    msdlist : list
        Accumulator for eigenfrequency arrays across samples.
    ds_grad : float
        Spectral dimension estimate for fitting guidance.
    time_start_ds, time_end_ds : float
        Time window bounds for anomalous exponent fitting.
    dl : float
        Walk dimension of the polymer (dl = df / dmin).
    """
    eigenlist = np.sqrt(np.abs(eigenlist))
    msdlist.append(eigenlist)
    if len(msdlist) == samples:
        lp = Q_(100, 'nanometer')
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f'averaged_msd_frequencies_{timestamp}.txt'
        eigenlist = list_averager(msdlist)
        export_eigenvalues(eigenlist,filename)
        _compute_and_plot_msd_curves(eigenlist, 1, ds_grad, dl, time_start_ds, time_end_ds, lp)
        _compute_and_plot_msd_curves(eigenlist, 0, ds_grad, dl, time_start_ds, time_end_ds, lp, '_with_trans')


def euclidean_distance(node1, node2):
    """Compute Euclidean distance between two 3D lattice nodes."""
    arr1 = node1.x, node1.y, node1.z
    arr2 = node2.x, node2.y, node2.z
    return discalc(arr1, arr2)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TOPOLOGICAL / CHEMICAL DISTANCE & SPECTRAL DIMENSION                  ║
# ║  BFS on the connectivity graph to measure d_min, plus eigenvalue       ║
# ║  density-of-states fitting to extract d_s.                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class WelfordAccumulator:
    """Numerically stable online accumulator for mean, variance, and SEM.

    Uses Welford's algorithm for single-pass computation without
    storing all observations. Suitable for streaming/incremental
    statistics over large sample counts.
    """

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2

    def get_mean(self):
        return self.mean

    def get_variance(self):
        return self.M2 / (self.n - 1) if self.n > 1 else 0.0

    def get_sem(self):
        return np.sqrt(self.get_variance()) / np.sqrt(self.n) if self.n > 1 else 0.0
def bfs_all_pairs_mean(matrix, conlist, num_bins, samples, average_dict, dslist, length):
    """Compute mean Euclidean distance vs topological distance and fit d_min.

    For all node pairs, computes BFS shortest-path distance (topological)
    and Euclidean distance, accumulating statistics via Welford's algorithm.
    After all samples, fits the power-law R ~ L^{1/d_min} to extract the
    topological/chemical dimension.

    Parameters
    ----------
    matrix : np.ndarray
        Kirchhoff/connectivity matrix; -1 entries indicate bonds.
    conlist : list of Node
        Polymer node objects with spatial coordinates.
    num_bins : int
        Unused (vestigial parameter).
    samples : int
        Number of samples to accumulate before fitting.
    average_dict : dict
        Maps topological distance (int) -> WelfordAccumulator.
    dslist : list
        Sample accumulator; triggers fitting when len == samples.
    length : int
        Polymer length (overwritten by matrix dimension internally).

    Returns
    -------
    float or None
        Fitted d_min exponent, or None if samples not yet complete.
    """
    n = matrix.shape[0]
    length = n
    distances = np.full((n, n), np.inf)  # Initialize distances with infinity

    # Convert the connectivity matrix to a CSR matrix.
    # We assume a connection is represented by -1.
    csr_mat = csr_matrix(matrix == -1)

    # BFS to calculate topological distances
    for start in range(n):
        queue = deque([start])
        visited = set([start])
        distances[start, start] = 0

        while queue:
            current = queue.popleft()
            # Retrieve neighbors from the CSR matrix.
            row_start = csr_mat.indptr[current]
            row_end = csr_mat.indptr[current + 1]
            neighbors = csr_mat.indices[row_start:row_end]
            for neighbor in neighbors:
                if neighbor not in visited:
                    visited.add(neighbor)
                    distances[start, neighbor] = distances[start, current] + 1
                    queue.append(neighbor)

        # After BFS, calculate distances between all pairs (start, j)
        for j in range(n):  # Iterate over all possible pairs
            if j != start:
                topo_distance = distances[start, j]
                if topo_distance != np.inf:  # Ignore disconnected nodes
                    R = euclidean_distance(conlist[start], conlist[j])
                    L = int(topo_distance)
                    if L not in average_dict:
                        average_dict[L] = WelfordAccumulator()
                    average_dict[L].update(R)

    if len(dslist) == samples:  # If we finished samples
        # Compute averages from the dictionary
        #window_size = int(len(average_dict)/30)
        window_size = int(10**(0.912*np.log10(length) - 2.1)) # lin equation, b was 1.87
        averaged_R = []
        averaged_L = []
        sems = []
        for L in sorted(average_dict.keys()):
            acc = average_dict[L]
            averaged_L.append(L)
            averaged_R.append(acc.get_mean())
            sems.append(acc.get_sem()) # Compute average L for this R
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        R_filename = f'averaged_R_{timestamp}.txt'
        L_filename = f'averaged_L_{timestamp}.txt'
        SEMS_filename = f'averaged_dl_sems_{timestamp}.txt'
        export_eigenvalues(averaged_R, R_filename)
        export_eigenvalues(averaged_L, L_filename)
        export_eigenvalues(sems, SEMS_filename)
        # Log-transform the averaged distances
        log_r = np.log10(averaged_R)
        log_l = np.log10(averaged_L)

        # Scatter plot of the averaged data
        plt.figure(figsize=(9, 6), dpi=300)
        averaged_R = np.array(averaged_R)
        averaged_L = np.array(averaged_L)
        plt.errorbar(averaged_R, averaged_L, yerr=sems, fmt='o', capsize=2)
        print(np.min(sems), np.max(sems))
        plt.xlabel("Euclidean Distance", fontsize=14)
        plt.ylabel("Topological Distance",fontsize =14)
        plt.title(f"Averaged Topological Distance vs Euclidean for N = {length} and {len(dslist)} samples")
      #  plt.grid(True, which="both", linestyle="--", linewidth=0.5)
        plt.grid(False)
        plt.tight_layout()
        plt.legend()
        fitting_r_value = 0.998
        # Fit a line to the log-log data to compute slope
        #slope, intercept, r_value, std_err, bin_start, bin_end = gradient_descent_fit(log_r[:30], log_l[:30])
        start, end, best_slope, r_value, std_err, best_intercept = find_linear_region(averaged_R, averaged_L, window_size,fitting_r_value)
       # plt.axvspan(log_r[start], log_r[end], color='yellow', alpha=0.2,
       #             label=f"Linear Region, R^2 = {r_value**2:.3f}")
        y_fit = 10 ** (best_intercept) * np.array(averaged_R[start:end]) ** best_slope
        #slope, intercept, r_value, p_value, std_err = stats.linregress(log_r, log_l)
        plt.loglog(averaged_R[start:end], y_fit, color='red', linestyle='solid',
                 label=f"Fit: $d_{{\mathrm{{min}}}}$ = {best_slope:.2f} ± {std_err:.3f}, $R^2$ = {r_value**2:.3f}")

        #slope, intercept, r_value, p_value, std_err = stats.linregress(log_r, log_l)
       # plt.plot([], [], ' ', label=f"Pearson correlation = {r_value:.3f}")
        plt.legend()
        if OUTPUT_DIR:
            plt.savefig(os.path.join(OUTPUT_DIR, 'chemical_dimension_dmin.png'), dpi=300, bbox_inches='tight')
        plt.show()

        return best_slope
    else:
        return None



def manual_spectal_dim(eiganvalues_sorted,dslist,samples,percent):
    """Compute spectral dimension d_s from eigenvalue density of states.

    Accumulates eigenvalue spectra across samples, averages, then fits
    the integrated density of states G(omega) ~ omega^{d_s} in log-log
    space. Returns the fitted d_s and the corresponding time window
    for MSD anomalous-exponent fitting.

    Parameters
    ----------
    eiganvalues_sorted : array-like
        Sorted Kirchhoff eigenvalues for one polymer sample.
    dslist : list
        Accumulator for eigenfrequency arrays across samples.
    samples : int
        Number of samples to accumulate before fitting.
    percent : float
        Fraction of eigenvalues to retain (overridden internally to 1).

    Returns
    -------
    (d_s, time_start, time_end) or (None, None, None)
        Spectral dimension and corresponding MSD time window when complete.
    """
    length = len(eiganvalues_sorted)
    window_size = int(length/2)+300
    percent = 1 
    exclusion = 0 # use exclusion = 1 to remove the translational mode
    eigenvalues_sorted = eiganvalues_sorted[1:int(length*percent)] # remove first freq to remove translation movement
    eigenvalues_sorted = np.sqrt(eigenvalues_sorted) # freq from eigenvalues
    gw = np.arange(1,int(length*percent),1)
    dslist.append(eigenvalues_sorted)
    if len(dslist) == samples: # need to change this condition, if no SAW is found this wont work
     eigenvalues_sorted = list_averager(dslist)
     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
     log_eigenvalues_sorted = np.log10(eigenvalues_sorted)
     log_eigenvalues_sorted = np.array(log_eigenvalues_sorted)
     loggw = np.log10(gw)
     fitting_r_value = 0.999
     plt.figure(figsize=(8, 6), dpi=600)
     start, end, best_ds, r_value, std_err, best_intercept = find_linear_region(eigenvalues_sorted, gw, window_size,fitting_r_value)
     plt.scatter(eigenvalues_sorted, gw, color='blue', label='Discrete amplitudes', marker = 7)
     plt.xlabel("$\omega$", fontsize=20)
     plt.ylabel("G($\omega$)", fontsize=20)
    # y_fit = best_ds * eigenvalues_sorted[start:end] + best_intercept
     y_fit = 10 ** (best_intercept) * np.array(eigenvalues_sorted[start:end]) ** best_ds
     plt.loglog(eigenvalues_sorted[start:end], y_fit, color="red", linewidth=2, label=f"$d_s$ = {best_ds:.3f} ± {std_err:.3f}, $R^2$ = {r_value**2:.3f}")
    # plt.axvspan(log_eigenvalues_sorted[start], log_eigenvalues_sorted[end], color='yellow', alpha=0.2,
     #            label=f"Linear Region, R^2 = {r_value**2:.3f}")
     plt.title(f"avg ds = {best_ds:.3f} ± {std_err:.3f} for {samples} samples and polymer length N = {length}")
     plt.legend()
     plt.tight_layout()
     plt.grid(False)
     if OUTPUT_DIR:
         plt.savefig(os.path.join(OUTPUT_DIR, 'spectral_dimension.png'), dpi=300, bbox_inches='tight')
     plt.show()
     time_start = eigenvalues_sorted[end]
     time_start = 1 / (time_start ** 2)
     time_end = eigenvalues_sorted[0]
     time_end = 1 / (time_end ** 2)
     return best_ds, time_start, time_end
    else:
        return None, None, None

def index_list_generator(path):
    """Select random monomer indices for crosslink placement (5% probability each)."""
    chance = 0.05 # chance for random crosslink, 5% fits exactly to 1.2
    index_list = []
    for index in range(len(path)):
        if random.random() < chance:
            index_list.append(index)
    return index_list

def dsfinder(path,path_set,dslist,samples,msdlist,euclist,toplist, dmin_dict,df):
    """Per-sample spectral and chemical-distance analysis dispatcher.

    Builds the connectivity graph from a polymer path, computes Kirchhoff
    eigenvalues, extracts spectral dimension d_s, mean chemical distance
    d_min via BFS, and triggers MSD analysis when all samples are collected.

    Parameters
    ----------
    path : list of (int, int, int)
        Monomer coordinates for one sample.
    path_set : set of (int, int, int)
        Occupied lattice sites.
    dslist : list
        Accumulator for spectral dimension values.
    samples : int
        Total expected sample count.
    msdlist : list
        Accumulator for MSD eigenfrequency data.
    euclist, toplist : list
        Accumulators for Euclidean/topological distance data.
    dmin_dict : dict
        Accumulating chemical-distance results.
    df : float
        Fractal dimension from prior measurement; used to compute dl = df/dmin.
    """
    percent = 0.02 # it was 0.02 before, tune it and see what fits best
    num_bins = 40
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
   # dslist.append([])
    matrix_file = f'connectivity_matrix_{timestamp}.txt'
    eigenvalues_file = f'eigenvalues_sorted_{timestamp}.txt'
    conlist_file = f'conlist_{timestamp}.txt'
    conlist = connectivity_generator(path)
    connectivity_matrix = create_connectivity_matrix(conlist)
    index_list = index_list_generator(path)
    random_connectivity_generator(conlist,path_set,index_list,connectivity_matrix) # all for ds test
   # matrix_export_for_sadhana(conlist)
    eigenvalues, eigenvectors = calculate_eigenvalues_and_eigenvectors(connectivity_matrix)
    eigenvalues_sorted = sort_eigenvalues(eigenvalues)
    #export_eigenvalues(eigenvalues_sorted,eigenvalues_file)
    #export_connectivity_matrix(connectivity_matrix, matrix_file)
    #export_conlist(conlist, conlist_file)
    #matrix_export_for_sadhana(conlist) # export functions
    dmin = None
    ds, time_start_ds, time_end_ds = manual_spectal_dim(eigenvalues_sorted,dslist,samples,percent)
    dmin = bfs_all_pairs_mean(connectivity_matrix, conlist, num_bins, samples, dmin_dict, dslist, len(eigenvalues))
    #dmin = 1.84 # if you want to manually insert a dmin
    if df != None and dmin != None:
        dl = df/dmin
    else:
        dl = None
   # dl = df/1.9
    time_msd(eigenvalues_sorted,percent,samples,msdlist,ds,time_start_ds, time_end_ds, dl)






#### square generator check, here we tested different structures to ensure correct d_s behavior

def squaregenerator(size):
    path = []
    k = 0
    for i in range(size):
        for j in range(size):
            for k in range(size):
             path.append((i,j,k))
   # print (path)
    return path

def twodsquaregenerator(size):
    path = []
    k = 0
    for i in range(size+10):
        for j in range(size):
             path.append((i,j,k))
    return path


def square_connector(nodepath):
    for i, node1 in enumerate(nodepath):
        for node2 in nodepath[i+1:]:  # Only check pairs once
            # Calculate Euclidean distance
            distance = abs((node1.x - node2.x)) + abs((node1.y - node2.y)) + abs((node1.z - node2.z))
            if distance == 1:  # Check if distance is exactly 1
                if all(conn['index'] != node2.index for conn in node1.connectivity):
                    node1.add_crosslink(node2)
    return nodepath


def connectivity_generator(path):
    nodepath = []
    for i in range(len(path)):
        node = Node(path[i][0], path[i][1], path[i][2],i)
        nodepath.append(node)
    return nodepath


def squaredscheck(size):
    dslist = []
    filename = r'data_used_in_paper\calibration\eigenvalues_sorted_3dcube.txt'
    path = squaregenerator(size)
    nodepath = connectivity_generator(path)
    nodepath = square_connector(nodepath)
    connectivity_matrix = create_connectivity_matrix(nodepath)
    eigenvalues, eigenvectors = calculate_eigenvalues_and_eigenvectors(connectivity_matrix)
    eigenvalues_sorted = sort_eigenvalues(eigenvalues)
    export_eigenvalues(eigenvalues_sorted,filename)
    manual_spectal_dim(eigenvalues_sorted,dslist,1,0.02)

  #  for i in range(len(eigenvalues)):
    #    eigenvalues[i] = np.sqrt(eigenvalues[i])
   # plot_spectral_dimension(eigenvalues)
  #  plot_spectral_dimension2(eigenvalues)



#squaredscheck(15)



################



# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  FRACTAL DIMENSION: BOX COUNTING & MASS-RADIUS SCALING                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def normalize_path(path):
    """Normalize 3D coordinates to the unit cube [0,1]^3 by linear rescaling per axis."""
    """
    Normalize a list of (x, y, z) points so that they fit in the unit cube [0,1]^3.
    We tried doing the box counting in different ways to get the most consistent behavior
    """
    xs, ys, zs = zip(*path)
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)

    dx = x_max - x_min
    dy = y_max - y_min
    dz = z_max - z_min

    # Avoid division by zero in degenerate cases.
    if dx == 0: dx = 1
    if dy == 0: dy = 1
    if dz == 0: dz = 1

    normalized = [((x - x_min) / dx,
                   (y - y_min) / dy,
                   (z - z_min) / dz) for x, y, z in path]
    return normalized


def box_counting_3d(path,boxlist,samples):
    """Estimate fractal dimension via 3D box counting with unit-cube normalization.

    Superseded by box_counting_sets_method which works in raw lattice coords.
    """
    """
    Perform 3D box counting on a normalized structure.

    After normalization, the object fits inside [0,1]^3, so the starting box size is L=1.
    The function reduces L by a given factor (default 2) each iteration until L < min_box_size.

    Returns two lists: box sizes (L) and the corresponding count of occupied boxes.
    """
    min_box_size = 1 / 64 # 16 was default
    reduction_factor = 2
    norm_path = normalize_path(path)
    L = 1.0  # Start with the unit cube.
    sizes = []
    counts = []

    while L >= min_box_size:
        occupied_boxes = set()
        # Determine the expected number of boxes per side at scale L.
        num_boxes = int(1 / L)

        for x, y, z in norm_path:
            # Determine which box the point falls into.
            bx = int(math.floor(x / L))
            by = int(math.floor(y / L))
            bz = int(math.floor(z / L))

            # Clip the index if the coordinate equals 1 exactly.
            bx = min(bx, num_boxes - 1)
            by = min(by, num_boxes - 1)
            bz = min(bz, num_boxes - 1)

            occupied_boxes.add((bx, by, bz))

        sizes.append(L)
        counts.append(len(occupied_boxes))
        L /= reduction_factor  # Reduce box size for the next iteration
    boxlist.append(counts)
    if len(boxlist) == samples:
        counts = list_averager(boxlist)
        df = plot_box_counting(sizes, counts, regression_range=(0, 4))
        return df
    else:
        return None


def detect_plateau(logM, window=3, threshold=0.1):
    """Detect plateau onset in a log curve via sliding-window slope check."""
    """Detect where the log-mass curve begins to flatten (plateau)."""
    for i in range(len(logM) - window):
        local_slopes = [logM[i + j + 1] - logM[i + j] for j in range(window)]
        if all(abs(slope) < threshold for slope in local_slopes):
            return i
    return len(logM)


def box_counting_sets_method(path,boxlist,samples,df_dict,index):
    """Primary box-counting fractal dimension estimator.

    Works in raw lattice coordinates with adaptive initial box size.
    Counts occupied boxes by hashing into integer-grid cells. Records
    per-sample d_f in df_dict, and produces a publication-quality
    averaged plot when all samples are collected.

    Parameters
    ----------
    path : list of (int, int, int)
        Monomer coordinates.
    boxlist : list
        Accumulator for (magnification, count, max_extent) triples.
    samples : int
        Total expected samples.
    df_dict : list of dict
        Per-sample fractal dimension results.
    index : int
        Current sample index.

    Returns
    -------
    float or None
        Fractal dimension when all samples collected; else None.
    """
    xs, ys, zs = zip(*path)
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)

    dx = x_max - x_min
    dy = y_max - y_min
    dz = z_max - z_min

    offsets = [0]
    count_avg = []
    mag = []
    out_count = []
    # Adaptive max box size based on structure extent
    max_extent = max(dx, dy, dz)
    initial_matrix_size = max(14, int(max_extent / 2))
    for offset in range(len(offsets)):
        count = []
        magnification = []
        bsize = initial_matrix_size
        while bsize >= 1:
            boxes = set()
            for point in path:
                x, y, z = point[0], point[1], point[2]
                set_x = int(x/bsize)
                set_y = int(y/bsize)
                set_z = int(z/bsize)
                boxes.add((set_x, set_y, set_z))
            box_count = len(boxes)
            count.append(box_count)
            magnification.append(bsize)
            if bsize > 14:
                bsize = bsize - max(1, bsize // 5)  # logarithmic-ish steps for large sizes
            else:
                bsize = bsize - 1
        count_avg.append(count)
        mag = magnification
        out_count = count
    count = list_averager(count_avg)
    log_count = np.log10(out_count)
    log_magnification = -np.log10(mag)
    # Auto-detect scaling range based on structure extent
    max_extent = max(dx, dy, dz)
    valid_fit = [i for i in range(len(mag)) if 2 <= mag[i] <= max_extent / 3]
    if len(valid_fit) >= 3:
        fit_s = valid_fit[0]
        fit_e = valid_fit[-1] + 1
    else:
        fit_s = 1
        fit_e = len(mag) - 1  # exclude box_size=1
    slope, intercept, _, _, std_err = stats.linregress(log_magnification[fit_s:fit_e], log_count[fit_s:fit_e])
    df_dict[index]["Box_df"] = slope
    df_dict[index]["Box_err"] = std_err
    df_dict[index]["Box_fit_pts"] = fit_e - fit_s  # box sizes used in fit
    boxlist.append((list(mag), list(count), float(max_extent)))
    if len(boxlist) == samples:
        # Align all samples to box sizes present in every sample.
        # Samples with larger extents produce extra large-box entries that others lack.
        mag_sets = [set(m) for m, _, _ in boxlist]
        common_mags = sorted(mag_sets[0].intersection(*mag_sets[1:]), reverse=True)
        mag_common = np.array(common_mags)
        counts_aligned = []
        for m_arr, c_arr, _ in boxlist:
            lut = dict(zip(m_arr, c_arr))
            counts_aligned.append([lut[b] for b in common_mags])
        counts = np.array(list_averager(counts_aligned))
        log_counts = np.log10(counts)
        log_mag_common = -np.log10(mag_common)
        # Fit range on the common set.  max_extent ≈ 2*initial_matrix_size, so
        # max_extent/3 ≈ 2/3*max(common_mags).
        avg_max_extent = sum(e for _, _, e in boxlist) / len(boxlist)
        valid_fit_c = [i for i in range(len(common_mags))
                       if 2 <= common_mags[i] <= avg_max_extent / 3]
        if len(valid_fit_c) >= 3:
            fit_sc, fit_ec = 0, len(common_mags)  # valid_fit_c[0] + 2, valid_fit_c[-1] + 1 # this controls the range
        else:
            fit_sc, fit_ec = 0, len(common_mags) - 1
        slope, intercept, rvalue, _, std_err = stats.linregress(
            log_mag_common[fit_sc:fit_ec], log_counts[fit_sc:fit_ec])
        coeffs = np.polyfit(log_mag_common[fit_sc:fit_ec], log_counts[fit_sc:fit_ec], 1)
        fractal_dim = slope

        _pub_style()
        fig, ax = plt.subplots(figsize=(10, 8))
         #       ax.scatter(mag_common, counts, color='0.6', marker='o', s=40, zorder=1,
                                                         # label='All data')
        ax.scatter(mag_common[fit_sc:fit_ec], counts[fit_sc:fit_ec], color='#2166ac',
                   marker='s', s=80, edgecolors='black', linewidths=0.8,
                   zorder=2, label='Fit range')
        fit_x_bc = np.logspace(np.log10(min(mag_common)), np.log10(max(mag_common)), 200)
        y_fit = 10 ** (coeffs[1]) * fit_x_bc ** -coeffs[0]
        ax.loglog(fit_x_bc, y_fit, linestyle='-', color='#b2182b', linewidth=2.5,
                  label=f'$d_f$ = {coeffs[0]:.3f} \u00b1 {std_err:.3f}\n$R^2$ = {rvalue**2:.3f}',
                  zorder=3)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Box size $\\ell$ [lattice units]')
        ax.set_ylabel('Number of occupied boxes $N(\\ell)$')
        ax.set_title(f'Box Counting:  $d_f$ = {fractal_dim:.3f} \u00b1 {std_err:.3f},  '
                     f'$\\nu$ = {1/fractal_dim:.3f}')
        ax.legend(frameon=True, fancybox=True)
        ax.tick_params(which='both', direction='in', top=True, right=True)
        fig.tight_layout()
        if OUTPUT_DIR:
            fig.savefig(os.path.join(OUTPUT_DIR, 'box_counting.png'))
        plt.close('all')
        return fractal_dim



def plot_box_counting(sizes, counts, regression_range=None):
    """Plot box-counting log-log data and extract fractal dimension via regression."""
    """
    Plot the log-log graph of 1/box_size versus number of boxes,
    perform a linear regression (optionally over a restricted range),
    and display the fractal dimension on the plot.

    regression_range: tuple (min_log_scale, max_log_scale) to restrict the regression.
    """
    log_sizes = np.log( np.array(sizes))
    log_counts = np.log(1/np.array(counts))

    # Optionally select a subset of the scales to perform regression,
    # e.g. to avoid undersampled small scales.
    if regression_range is not None:
        min_range, max_range = regression_range
        indices = (log_sizes >= min_range) & (log_sizes <= max_range)
        x_fit = log_sizes[indices]
        y_fit = log_counts[indices]
    else:
        x_fit = log_sizes
        y_fit = log_counts

    coeffs = np.polyfit(x_fit, y_fit, 1)
    slope, intercept,_,_,std_err = stats.linregress(x_fit, y_fit)

    fractal_dim = slope

    plt.figure(figsize=(8, 6))
    plt.scatter(log_sizes, log_counts, color='blue', label="Box-counting Data")
    plt.plot(log_sizes, np.poly1d(coeffs)(log_sizes), linestyle="dashed",
             color="red", label=f"slope = {coeffs[0]:.3f} ± {std_err:.3f}")

    plt.xlabel("log(1/box size)")
    plt.ylabel("log(box count)")
    plt.title(f"nu ≈ {1/fractal_dim:.3f}, df ≈ {fractal_dim:.3f} ± {std_err:.3f} ")
    plt.legend()
    plt.grid(False)
    plt.show()
    return fractal_dim






# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PATH I/O & GEOMETRY UTILITIES                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def read_path_from_txt(filename):
    """Read polymer path coordinates from a whitespace-delimited text file."""
    path = []
    with open(filename, 'r') as file:
        for line in file:
            # Remove whitespace and parentheses, then split by whitespace
            coords = line.strip().replace("(", "").replace(")", "").split()
            # Convert strings to integers and store as a tuple
            path.append(tuple(map(int, coords)))
    return path

def path_export(path, folder=None, index=None):
    """Export polymer path coordinates to a timestamped text file."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if folder is not None:
        os.makedirs(folder, exist_ok=True)
        idx_part = f"_{index}" if index is not None else ""
        file_name = os.path.join(folder, f"path{idx_part}_{timestamp}.txt")
    else:
        file_name = f"path_coordinates_{timestamp}.txt"
        if OUTPUT_DIR:
            file_name = os.path.join(OUTPUT_DIR, file_name)
    with open(file_name, 'w') as file:
        for x, y, z in path:
            file.write(f"{x} {y} {z}\n")

def path_export_list(path,filename):
    """Export path to a timestamped file with a custom filename prefix (unused)."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{filename}_{timestamp}.txt"
    with open(file_name, 'w') as file:
        for point in path:
            file.write(f"{point[0]} {point[1]} {point[2]}\n")
            # Print the full path to the exported file
    export_path = os.path.abspath(file_name)

def fisher_yates_shuffle(my_list):
    """In-place Fisher-Yates shuffle (unused alternative to random.shuffle).
    I used it initially to ensure proper randomness in the walk, since I wasn't sure why the SAW wasn't
    producin the correct Flory exponent. Later on I found out that the issue was the sampling and not the step randomness."""
    n = len(my_list)
    for i in range(n - 1, 0, -1):
        j = random.randint(0, i)
        my_list[i], my_list[j] = my_list[j], my_list[i]
    return my_list


direction_counts = [0, 0, 0, 0, 0, 0] # used to count directions in the random walk and ensure proper randomness, was used in debugging and is not used in the final code


class place:   # was used as a class in a failed calculation, might use later
    def __init__(self, path=None):
        self.R = 0  # End-to-end distance
        self.RG = 0  # Radius of gyration
        self.count = 0


def discalc(start, end):
    """Compute Euclidean distance between two 3D points."""
    xdis = (start[0] - end[0]) ** 2
    ydis = (start[1] - end[1]) ** 2
    zdis = (start[2] - end[2]) ** 2
    dis = math.sqrt(xdis + ydis + zdis)
    return dis


def startingpos(N):
    """Return center index of a 1D lattice of size N (unused legacy function)."""
    if N % 2 == 0:
        start = N / 2
    else:
        start = (N + 1) / 2
    return start


def arrgen(x, y, z):
    """Create a 3D nested list of zeros with dimensions x * y * z (unused)."""
    array_3d = [[[None for _ in range(z)] for _ in range(y)] for _ in range(x)]
    for i in range(x):
        for j in range(y):
            for k in range(z):
                array_3d[i][j][k] = 0
    return array_3d


def printfunc(path):
    """Plot a 3D visualization of the polymer path using matplotlib."""
    # print(list)
    x_values, y_values, z_values = zip(*path)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(x_values, y_values, z_values, c='b', marker='o')
    ax.plot(x_values, y_values, z_values)
    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_zlabel('Z axis')
    x_values = [coord[0] for coord in list(path)]
    y_values = [coord[1] for coord in list(path)]
    z_values = [coord[2] for coord in list(path)]

    # Set axis limits based on the min and max values from the path
    ax.set_xlim(min(x_values)-10, max(x_values)+10)
    ax.set_ylim(min(y_values)-10, max(y_values)+10)
    ax.set_zlim(min(z_values)-10, max(z_values)+10)

    # Set aspect ratio to be equal
    ax.set_box_aspect([max(x_values)-min(x_values)+20, max(y_values)-min(y_values)+20, max(z_values)-min(z_values)+20])  # (1:1:1 aspect ratio)
    plt.show()


def RGcalc(path):
    """Compute radius of gyration: Rg = sqrt((1/N) * sum_i |r_i - r_cm|^2)."""
    Rcm = [0,0,0]
    Rg = 0
    for i in range(len(path)):
        Rcm[0] += path[i][0]
        Rcm[1] += path[i][1]
        Rcm[2] += path[i][2]
    Rcm = (Rcm[0] / (len(path)), Rcm[1] / (len(path)), Rcm[2] / (len(path)))
    for i in range(len(path)):
        vec = [path[i][0] - Rcm[0], path[i][1] - Rcm[1], path[i][2] - Rcm[2]]
        Rg += vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2
    Rg = Rg / (len(path))
    Rg = math.sqrt(Rg)
    return Rg

def my_contact_probs(path,conthistory,samples,df_dict,index):
    """Compute contact probability P(s) vs chemical distance s.

    Contact criterion: Manhattan distance <= 1 on the lattice.
    Edge-trimmed (first/last N/15 monomers excluded to remove boundary effects).
    Vectorized numpy implementation. Accumulates across samples; when complete,
    log-bins the data, fits P(s) ~ s^alpha, and extracts d_f = -3/alpha.

    Parameters
    ----------
    path : list of (int, int, int)
        Monomer coordinates.
    conthistory : list
        Accumulator for per-sample contact arrays.
    samples : int
        Total expected samples.
    df_dict : list of dict
        Per-sample fractal dimension results.
    index : int
        Current sample index.
    """
    n = len(path)
    num_bins = 44
    max_s =  n 
    if max_s % 2 ==1:
        max_s += 1
    edge = int(n/15) # 15
    path = np.array(path)
    counts = np.zeros(max_s)
    valid_counts = np.zeros(max_s)
    for s in range(1, max_s):
        if s % 2 == 0:
            continue
        # Vectorised: compute Manhattan distance for all valid (i, i+s) pairs at once
        i_start = edge
        i_end   = n - s - edge
        if i_end <= i_start:
            continue
        diff = np.abs(path[i_start:i_end] - path[i_start + s:i_end + s])
        manhattan = diff[:, 0] + diff[:, 1] + diff[:, 2]
        counts[s]       = i_end - i_start
        valid_counts[s] = int(np.sum(manhattan <= 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        normalized_counts = np.where(counts > 0, valid_counts / counts, 0.0)
    chemical_distance = np.arange(1,max_s+1,2)
    normalized_counts = normalized_counts[chemical_distance]
    conthistory.append(normalized_counts)
   # individual_df_calculation_contact(df_dict, index, normalized_counts, chemical_distance, num_bins)
    if len(conthistory) == samples:
        normalized_counts = list_averager(conthistory)
        normalized_counts = np.array(normalized_counts)
        bin_edges = np.logspace(
            np.log10(chemical_distance[0]),
            np.log10(chemical_distance[-1]),
            num=num_bins + 1
        )
        bin_means = []
        bin_stds = []
        bin_centers = []
        bin_indices = np.digitize(chemical_distance, bins=bin_edges)
        for i in range(1, len(bin_edges)):
            mask = (bin_indices == i)
            if np.any(mask):
                bin_means.append(np.mean(normalized_counts[mask]))
                bin_stds.append(np.std(normalized_counts[mask]))
                bin_center = np.sqrt(bin_edges[i - 1] * bin_edges[i])
                bin_centers.append(bin_center)
            else:
                bin_means.append(np.nan)
                bin_stds.append(np.nan)
                bin_centers.append(np.sqrt(bin_edges[i - 1] * bin_edges[i]))

        # Filter out empty and zero-valued bins
        bin_centers = np.array(bin_centers)
        bin_means = np.array(bin_means)
        bin_stds = np.array(bin_stds)
        valid = (~np.isnan(bin_means)) & (bin_means > 0)
        bin_centers = bin_centers[valid]
        bin_means = bin_means[valid]
        bin_stds = bin_stds[valid]

        # Determine scaling range: exclude first 3 bins (lattice artifacts)
        # and last 2 bins (finite-chain effects)
        fit_start_cp = min(4, len(bin_centers) - 3)
        fit_end_cp = max(fit_start_cp + 3, len(bin_centers) - 12) # this controls the range

        _pub_style()
        fig, ax = plt.subplots(figsize=(10, 8))
        slope, intercept, rvalue, _, std_err = stats.linregress(
            np.log10(bin_centers[fit_start_cp:fit_end_cp]),
            np.log10(bin_means[fit_start_cp:fit_end_cp]))
        ddf = abs((-3/(slope**2))*std_err)

        # All binned data with error bars
        ax.errorbar(
            bin_centers,
            bin_means,
            yerr=bin_stds,
            fmt='o',
            capsize=5,
            capthick=1.5,
            markersize=8,
            elinewidth=1.5,
            color='#2166ac',
            markeredgecolor='black',
            markeredgewidth=0.6,
            label='Contact Probability',
            zorder=2
        )

        # Highlight the fitting range with open circles
        ax.scatter(
            bin_centers[fit_start_cp:fit_end_cp],
            bin_means[fit_start_cp:fit_end_cp],
            s=140, facecolors='none', edgecolors='#b2182b', linewidths=2.2,
            label=f'Fitting range', #            label=f'Fitting range (bins {fit_start_cp+1}\u2013{fit_end_cp})',

            zorder=3
        )

        # Fit line (only over fitting range)
        fit_x = np.logspace(np.log10(bin_centers[0]),
                            np.log10(bin_centers[-1]), 100)
        ax.plot(fit_x, 10**(intercept) * fit_x ** slope, '-',
                color='#b2182b', linewidth=3,
                label=f'Fit: $\\alpha$ = {-slope:.3f} ± {std_err:.3f}, $R^2$ = {rvalue**2:.3f}')

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Chemical Distance $s$ [monomers]')
        ax.set_ylabel('Contact Probability $P(s)$')
        ax.set_title(f'$d_f$ = {-3/slope:.3f} ± {ddf:.3f},  $R^2$ = {rvalue**2:.3f},  N = {n}')
        ax.tick_params(which='both', direction='in', top=True, right=True)
        ax.legend(frameon=True, fancybox=True)
        fig.tight_layout()
        if OUTPUT_DIR:
            fig.savefig(os.path.join(OUTPUT_DIR, 'contact_probability.png'))
        plt.close('all')
        df_dict[0]["Con_Final"] = -3/slope





# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  ENERGY FUNCTIONS & BOLTZMANN WEIGHTING                                ║
# ║  VDW-like pairwise energy (1/r^6) and Boltzmann move selection.        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def VDWE(x, y, z, i, j, k):
    """Pairwise van der Waals energy E = 1/r^6 (returns 0 for self-interaction)."""
    if (x, y, z) == (i, j, k):
        return 0
    energy = discalc([x, y, z], [i, j, k])
    energy = 1 / (energy ** 6)
    return energy


def Escanner(x, y, z, path, depth):
    """Sum VDW energy of site (x,y,z) with all occupied sites in a (2*depth+1)^3 cube."""
    energy = 0
    for i in range(x - depth, x + depth+1): # we add +1 because of how python handles indices
        for j in range(y - depth, y + depth+1):
            for k in range(z - depth, z + depth+1):
                if (i, j, k) in path: # change this to path_set
                    energy += VDWE(x, y, z, i, j, k)

    return energy

def BoltzE(possible_moves,W):
    """Boltzmann-weight candidate moves and reorder by probabilistic sampling.

    Each move's probability is p_i = exp(W * E_i) / Z, where E_i is the
    local VDW energy. W -> 0: equiprobable (standard SAW); W >> 0: collapsed globule.

    Parameters
    ----------
    possible_moves : list of [x, y, z, energy]
        Candidate next positions with their local energies.
    W : float
        Boltzmann weight parameter.

    Returns
    -------
    list
        Moves reordered by weighted random sampling without replacement.
    """
  # W will act as the unitless energy constant, W -> inf we will get simple VDW distribution
        # W -> 0 we will get SAW
    esum = 0
    for i in range(len(possible_moves)):
        esum += math.exp(W*possible_moves[i][-1]) # total sum of energy
    for i in range(len(possible_moves)):
        possible_moves[i][-1] = math.exp(W*possible_moves[i][-1])/esum # reduces each energy to a probability
    probabilities = [move[-1] for move in possible_moves]
    chosen_indices = np.random.choice(len(possible_moves), size=len(possible_moves), replace=False, p=probabilities) # random choice based on probability
    shuffled_possible_moves = [possible_moves[i] for i in chosen_indices] # sorts based on index
    return shuffled_possible_moves


# ── MC equilibration functions to reduce kinetic growth bias ──────────────

# 90° and 180° rotations of the cubic lattice (excluding identity)
LATTICE_ROTATIONS = [
    lambda dx, dy, dz: (dx, -dz, dy),    # Rx +90
    lambda dx, dy, dz: (dx, dz, -dy),     # Rx -90
    lambda dx, dy, dz: (dz, dy, -dx),     # Ry +90
    lambda dx, dy, dz: (-dz, dy, dx),     # Ry -90
    lambda dx, dy, dz: (-dy, dx, dz),     # Rz +90
    lambda dx, dy, dz: (dy, -dx, dz),     # Rz -90
    lambda dx, dy, dz: (dx, -dy, -dz),    # Rx 180
    lambda dx, dy, dz: (-dx, dy, -dz),    # Ry 180
    lambda dx, dy, dz: (-dx, -dy, dz),    # Rz 180
]

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MONTE CARLO EQUILIBRATION                                             ║
# ║  Pivot moves + corner flips (good for W ~ 0, SAW regime).             ║
# ║  Rosenbluth tail regrowth         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def compute_site_energy(pos, occupied_set, depth=1):
    """Compute VDW energy of a site from occupied neighbours (tuple/set interface for MC moves)."""
    """Compute VDW energy of a site with all occupied sites in its 3x3x3 neighborhood."""
    x, y, z = pos
    energy = 0
    for di in range(-depth, depth + 1):
        for dj in range(-depth, depth + 1):
            for dk in range(-depth, depth + 1):
                nb = (x + di, y + dj, z + dk)
                if nb != pos and nb in occupied_set:
                    energy += VDWE(x, y, z, nb[0], nb[1], nb[2])
    return energy

def pivot_move(path, path_set, W):
    """Attempt a single pivot MC move: rotate tail around a random interior monomer.

    Picks a random interior monomer as pivot, applies a random 90/180-degree
    lattice rotation to the tail segment. Checks self-intersection and applies
    Metropolis acceptance for W > 0. Modifies path and path_set in place.

    Returns True if accepted, False otherwise.
    """
    """Attempt a single pivot move. Returns True if accepted."""
    n = len(path)
    pivot_idx = random.randint(1, n - 2)
    px, py, pz = path[pivot_idx]
    rot = random.choice(LATTICE_ROTATIONS)

    new_tail = []
    for i in range(pivot_idx + 1, n):
        dx = path[i][0] - px
        dy = path[i][1] - py
        dz = path[i][2] - pz
        ndx, ndy, ndz = rot(dx, dy, dz)
        new_tail.append((px + ndx, py + ndy, pz + ndz))

    new_tail_set = set(new_tail)
    if len(new_tail_set) != len(new_tail):
        return False  # self-intersection in rotated tail
    head_set = set(path[:pivot_idx + 1])
    if head_set & new_tail_set:
        return False  # overlap with head

    if W > 0:
        old_tail = path[pivot_idx + 1:]
        E_old = sum(compute_site_energy(s, head_set) for s in old_tail)
        E_new = sum(compute_site_energy(s, head_set) for s in new_tail)
        delta_E = E_new - E_old
        if delta_E < 0 and random.random() >= math.exp(W * delta_E):
            return False

    for i, new_pos in enumerate(new_tail):
        old_pos = path[pivot_idx + 1 + i]
        path_set.discard(old_pos)
        path_set.add(new_pos)
        path[pivot_idx + 1 + i] = new_pos
    return True

def corner_flip_move(path, path_set, W):
    """Attempt a Verdier-Stockmayer corner-flip MC move on an interior monomer.

    Reflects monomer i across the line connecting i-1 and i+1.
    Checks self-avoidance and Metropolis acceptance.
    Returns True if accepted, False otherwise.
    """
    """Attempt a single corner-flip (Verdier-Stockmayer) move. Returns True if accepted."""
    n = len(path)
    i = random.randint(1, n - 2)
    old_pos = path[i]
    new_pos = (path[i-1][0] + path[i+1][0] - old_pos[0],
               path[i-1][1] + path[i+1][1] - old_pos[1],
               path[i-1][2] + path[i+1][2] - old_pos[2])
    if new_pos == old_pos:
        return False  # straight segment
    if new_pos in path_set:
        return False  # occupied

    if W > 0:
        others_set = path_set - {old_pos}
        E_old = compute_site_energy(old_pos, others_set)
        E_new = compute_site_energy(new_pos, others_set)
        delta_E = E_new - E_old
        if delta_E < 0 and random.random() >= math.exp(W * delta_E):
            return False

    path_set.discard(old_pos)
    path_set.add(new_pos)
    path[i] = new_pos
    return True

def mc_equilibrate(path, W, num_pivots=None, num_flips=None):
    """Equilibrate SAW via pivot moves + corner flips.

    Default: 10*N pivots + 50*N corner flips. Best for W ~ 0 (SAW regime)
    where pivots have high acceptance rate.

    Returns (path, pivot_accepted, flip_accepted).
    """
    """Equilibrate a SAW configuration using pivot and corner-flip MC moves.
    For collapsed polymers (W > 0), pivot acceptance is very low so we rely
    mainly on corner flips.  For SAW (W ~ 0), pivots are efficient."""
    n = len(path)
    if num_pivots is None:
        num_pivots = 10 * n
    if num_flips is None:
        num_flips = 50 * n

    path = [tuple(p) for p in path]
    path_set = set(path)

    pivot_accepted = 0
    for _ in range(num_pivots):
        if pivot_move(path, path_set, W):
            pivot_accepted += 1

    flip_accepted = 0
    for _ in range(num_flips):
        if corner_flip_move(path, path_set, W):
            flip_accepted += 1

    return path, pivot_accepted, flip_accepted


def rosenbluth_regrow_tail(path, path_set, W, regrow_len=None, depth=1):
    """Rosenbluth tail regrowth MC move (Siepmann-Frenkel acceptance).

    Cuts the last ~5% of the chain and regrows with Boltzmann-weighted
    Rosenbluth sampling. Accepts/rejects via old/new Rosenbluth weight ratio.
    Much more effective than pivots for collapsed (high-W) polymers where
    pivots have near-zero acceptance rate.

    Parameters
    ----------
    path : list
        Chain coordinates (modified in place on acceptance).
    path_set : set
        Occupied sites (modified in place on acceptance).
    W : float
        Boltzmann weight.
    regrow_len : int or None
        Number of tail monomers to regrow (default: max(5, N//20)).
    depth : int
        VDW interaction range (default 1 = nearest neighbours).

    Returns True if accepted, False otherwise.
    """
    """Attempt a Rosenbluth chain-regrowth move on the tail of the path.
    Cuts the last `regrow_len` monomers and regrows them with Rosenbluth
    weighting, accepting/rejecting via ratio of new/old Rosenbluth weights.
    Much more effective than pivot for collapsed (high-W) polymers.
    Returns True if accepted."""
    n = len(path)
    if regrow_len is None:
        # 5% of chain, no hard cap — scales with N so large polymers get meaningful coverage.
        # For dense globules the algorithm returns False early when trapped, so the cost
        # of a longer regrow_len is bounded by local density, not the requested length.
        regrow_len = max(5, n // 20)
    if regrow_len >= n - 1:
        regrow_len = n // 4

    cut_start = n - regrow_len
    head = path[:cut_start]
    head_set = set(head)
    old_tail = path[cut_start:]

    # Compute old Rosenbluth weight.
    # At step k we need the sum of Boltzmann weights over all valid neighbours of
    # the PRECEDING position (head[-1] for k=0, old_tail[k-1] for k>0) — mirroring
    # exactly how new_W_weight is built.  Using neighbours of pos (old_tail[k]) instead
    # is an off-by-one error that breaks the Siepmann-Frenkel acceptance criterion.
    old_W_weight = 1.0
    temp_set = set(head)
    for k, pos in enumerate(old_tail):
        prev_pos = head[-1] if k == 0 else old_tail[k - 1]
        x, y, z = prev_pos   # look at neighbours of the position that PRECEDED pos
        neighbors = [(x+1,y,z),(x-1,y,z),(x,y+1,z),(x,y-1,z),(x,y,z+1),(x,y,z-1)]
        boltz_sum = 0.0
        for nb in neighbors:
            if nb not in temp_set:
                e = Escanner(nb[0], nb[1], nb[2], temp_set, depth)
                boltz_sum += math.exp(W * e)
        if boltz_sum == 0:
            old_W_weight = 0
            break
        old_W_weight *= boltz_sum
        temp_set.add(pos)

    # Regrow new tail
    new_tail = []
    new_tail_set = set()
    new_W_weight = 1.0
    current_set = set(head)
    anchor = head[-1]

    for step in range(regrow_len):
        if step == 0:
            x, y, z = anchor
        else:
            x, y, z = new_tail[-1]

        neighbors = [(x+1,y,z),(x-1,y,z),(x,y+1,z),(x,y-1,z),(x,y,z+1),(x,y,z-1)]
        valid = []
        weights = []
        for nb in neighbors:
            if nb not in current_set and nb not in new_tail_set:
                e = Escanner(nb[0], nb[1], nb[2], current_set | new_tail_set, depth)
                w = math.exp(W * e)
                valid.append(nb)
                weights.append(w)

        if len(valid) == 0:
            return False  # trapped, reject

        w_sum = sum(weights)
        new_W_weight *= w_sum
        probs = [w / w_sum for w in weights]
        idx = np.random.choice(len(valid), p=probs)
        chosen = valid[idx]
        new_tail.append(chosen)
        new_tail_set.add(chosen)
        current_set.add(chosen)  # for energy of next step

    # Metropolis acceptance: min(1, W_new / W_old)
    if old_W_weight > 0:
        ratio = new_W_weight / old_W_weight
    else:
        ratio = 1.0  # old was trapped, always accept

    if ratio >= 1.0 or random.random() < ratio:
        # Accept: update path and path_set
        for pos in old_tail:
            path_set.discard(pos)
        for i, pos in enumerate(new_tail):
            path[cut_start + i] = pos
            path_set.add(pos)
        return True
    return False


def mc_equilibrate_collapsed(path, W, num_regrow=None, num_flips=None):
    """Equilibrate collapsed polymer via Rosenbluth regrowth + corner flips.

    Default: min(N, 2000) regrowth attempts + 5*N flips.
    Preferred for W > 0 (globule regime). Keeps path[0] fixed at origin
    for valid subchain scaling analysis.

    Returns (path, regrow_accepted, flip_accepted).
    """
    """Equilibrate a collapsed polymer using Rosenbluth regrowth + corner flips.
    This is the preferred method for W > 0.
    Tail-only regrowth keeps path[0] fixed at the walk origin, which is required
    for valid subchain-scaling measurements (Rg(k) vs k and R(k) vs k)."""
    n = len(path)
    if num_regrow is None:
        # Each attempt regrows ~5% of the chain (n//20 monomers). Cap at 2000 attempts
        # to stay practical for large N; for small N n is the natural limit.
        num_regrow = min(n, 2000)
    if num_flips is None:
        num_flips = 5 * n

    path = [tuple(p) for p in path]
    path_set = set(path)

    regrow_accepted = 0
    for _ in range(num_regrow):
        if rosenbluth_regrow_tail(path, path_set, W):
            regrow_accepted += 1

    flip_accepted = 0
    for _ in range(num_flips):
        if corner_flip_move(path, path_set, W):
            flip_accepted += 1

    return path, regrow_accepted, flip_accepted




# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PER-SAMPLE FRACTAL DIMENSION CALCULATIONS                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def individual_df_calculation(path,R_values, RG_values,df_dict,index):
    """Compute fractal dimension from subchain R and Rg scaling for one sample.

    Fits log10(observable) vs log10(subchain length), skipping the first
    min(50, N//5) points to avoid lattice artifacts.
    Results stored in df_dict[index] as R_df, R_err, RG_df, RG_err, RG_fit_pts.
    """
    N = len(path)
    # Exclude small N to avoid lattice-scale artifacts in the scaling fit
    fit_start = min(50, N // 5)
    indices = list(range(fit_start, N))
    log_N = [math.log10(i) for i in indices]
    log_R = [math.log10(max(R_values[i], 1e-10)) for i in indices]
    log_RG = [math.log10(max(RG_values[i], 1e-10)) for i in indices]
    slope, intercept, _, _, std_err = stats.linregress(log_N, log_R)
    ddf = abs(1 / (slope ** 2)) * std_err
    df_dict[index]["R_df"] = 1/slope
    df_dict[index]["R_err"] = ddf
    slope, intercept, _, _, std_err = stats.linregress(log_N, log_RG)
    ddf = abs(1 / (slope ** 2)) * std_err
    df_dict[index]["RG_df"] = 1/slope
    df_dict[index]["RG_err"] = ddf
    df_dict[index]["RG_fit_pts"] = len(indices)  # subchain lengths used in fit


def individual_df_calculation_contact(df_dict,index,normalized_counts,chemical_distance,num_bins):
    """Compute fractal dimension from contact probability P(s) ~ s^{-3/d_f} for one sample.

    Log-bins normalized contact counts, fits interior bins (excluding first 3
    for lattice artifacts and last 2 for finite-size effects).
    Stores Con_df, Con_err, Con_fit_bins in df_dict[index].
    """
    normalized_counts = np.array(normalized_counts, dtype=float)
    bin_edges = np.logspace(
        np.log10(chemical_distance[0]),
        np.log10(chemical_distance[-1]),
        num=num_bins + 1
    )
    bin_means = []
    bin_stds = []
    bin_centers = []
    bin_indices = np.digitize(chemical_distance, bins=bin_edges)
    for i in range(1, len(bin_edges)):
        mask = (bin_indices == i)
        if np.any(mask):
            bin_means.append(np.mean(normalized_counts[mask]))
            bin_stds.append(np.std(normalized_counts[mask]))
            bin_center = np.sqrt(bin_edges[i - 1] * bin_edges[i])
            bin_centers.append(bin_center)
        else:
            bin_means.append(np.nan)
            bin_stds.append(np.nan)
            bin_centers.append(np.sqrt(bin_edges[i - 1] * bin_edges[i]))

    # Filter out empty and zero-valued bins
    bin_centers = np.array(bin_centers)
    bin_means = np.array(bin_means)
    bin_stds = np.array(bin_stds)
    valid = (~np.isnan(bin_means)) & (bin_means > 0)
    bin_centers = bin_centers[valid]
    bin_means = bin_means[valid]
    bin_stds = bin_stds[valid]

    # Exclude first 3 bins (lattice artifacts) and last 2 bins (finite-size effects)
    fit_start = min(3, len(bin_centers) - 3)
    fit_end = max(fit_start + 3, len(bin_centers) - 2)
    slope, intercept,_,_,std_err = stats.linregress(np.log10(bin_centers[fit_start:fit_end]), np.log10(bin_means[fit_start:fit_end]))
    ddf = abs((-3/(slope**2))*std_err)
    df_dict[index]['Con_df'] = -3/slope
    df_dict[index]['Con_err'] = ddf
    df_dict[index]['Con_fit_bins'] = fit_end - fit_start  # log bins used in fit


def count_non_empty_boxes(x, y, z, box_size):
    max_coord = max(np.max(x), np.max(y), np.max(z))
    grid_size = int(np.ceil(max_coord / box_size))
    if grid_size <= 0:
        return 0  # Handle cases where grid can't be formed

    x_scaled = x / box_size
    y_scaled = y / box_size
    z_scaled = z / box_size

    ix = (x_scaled.astype(int)) + 1
    iy = (y_scaled.astype(int)) + 1
    iz = (z_scaled.astype(int)) + 1

    valid = (ix >= 1) & (ix <= grid_size) & (iy >= 1) & (iy <= grid_size) & (iz >= 1) & (iz <= grid_size)
    ix_valid = ix[valid]
    iy_valid = iy[valid]
    iz_valid = iz[valid]

    boxes = set(zip(ix_valid, iy_valid, iz_valid))
    return len(boxes)

def log_log_regression(box_sizes, boxes_required):
    log_x = np.log(box_sizes)
    log_y = np.log(boxes_required)
    n = len(log_x)
    sum_log_x = np.sum(log_x)
    sum_log_y = np.sum(log_y)
    sum_log_xy = np.sum(log_x * log_y)
    sum_log_x2 = np.sum(log_x ** 2)

    denominator = n * sum_log_x2 - sum_log_x ** 2
    if denominator == 0:
        return 0.0, 0.0  # Avoid division by zero
    slope = (n * sum_log_xy - sum_log_x * sum_log_y) / denominator
    intercept = (sum_log_y - slope * sum_log_x) / n
    return slope, intercept




# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CHAIN GROWTH: BOLTZMANN-WEIGHTED SELF-AVOIDING WALK                   ║
# ║  Iterative depth-first search on a 3D cubic lattice with               ║
# ║  Boltzmann-weighted move selection.                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def SAWiterative(path, length, start_x, start_y, start_z, xhist, yhist, zhist, index,W,conthistory,max_s,RGhistory,dslist,samples,msdlist,euclist,toplist,dmin_dict,boxlist,df_dict,contact_matrix_avg):
    """Grow a Boltzmann-weighted self-avoiding walk on a 3D cubic lattice.

    Algorithm:
    1. Start at (start_x, start_y, start_z). Use an explicit stack (not recursion).
    2. At each new position: scan 6 NN moves with Escanner for local VDW energy,
       reorder via BoltzE to bias selection by exp(W * E).
    3. If chain reaches target length: optionally MC-equilibrate, then run all
       per-sample analyses (box counting, contact probability, subchain Rg/R scaling).
    4. If all moves exhausted at a node: backtrack. Give up after >10k backtracks.

    Took me a while to write this algorithm from scratch since I didn't see it written anywhere in this way.
    If you remove all the data storing functions (xhist, yhist, zhist, RGhistory, conthistory, etc.) this algorithm
    generates extremely fast SAW for very large N. 

    Parameters
    ----------
    path : list
        Growing chain coordinates (mutated in place).
    length : int
        Target chain length N.
    start_x, start_y, start_z : int
        Origin coordinates (typically 0, 0, 0).
    xhist, yhist, zhist : 2D np.ndarray [samples x (length+1)]
        Coordinate histories for all samples.
    index : int
        Current sample index.
    W : float
        Boltzmann weight (0 = pure SAW, >0 = attraction/collapse).
    conthistory : list
        Contact probability accumulator.
    max_s : int
        Maximum chemical distance for contact analysis.
    RGhistory : 2D np.ndarray [samples x (length+1)]
        Rg at each subchain length.
    dslist, msdlist, euclist, toplist : list
        Various observable accumulators.
    samples : int
        Total number of samples.
    dmin_dict : defaultdict
        Chemical distance statistics.
    boxlist : list
        Box-counting intermediate data.
    df_dict : list of dict
        Per-sample fractal dimension results.
    contact_matrix_avg : 2D np.ndarray
        Accumulated contact matrix.

    Returns
    -------
    int
        1 if chain grown successfully, 0 if growth failed (>10k backtracks).
    """
    energy = 0 # initiates energy as 0, i don't think i used it
    backtracker = 0 # counter for how many backtracks
    path_set = set()
    depth = 1  # used for depth of search in energy calculations
    possible_moves = [[start_x, start_y, start_z + 1, 0], [start_x + 1, start_y, start_z, 0],
                      [start_x - 1, start_y, start_z, 0],
                      [start_x, start_y + 1, start_z, 0], [start_x, start_y - 1, start_z, 0],
                      [start_x, start_y, start_z - 1, 0]]
    random.shuffle(possible_moves)
    stack = [[start_x, start_y, start_z, 0, possible_moves]] # initial stack

    while stack:
        before = stack[-1]
        x, y, z, step_index, possible_moves = stack[-1] # initiate values
        # change from path_set to path if you don't want to create a set
        if ((x, y, z) in path_set or step_index == 6): # if node exists or we tried all options, there's probably a better way to do this without step index
            if len(stack) > 1: # this somehow fixed an issue
                stack.pop()
            x, y, z, step_index, possible_moves = stack[-1]  # return the values to prev stack

        if step_index == 0:  # if we need to initiate the current location
            path.append((x, y, z)) # add to path list
            path_set.add((x,y,z))
            possible_moves = [[x + 1, y, z, Escanner(x+1, y, z, path_set, depth)],
                              [x - 1, y, z, Escanner(x-1, y, z, path_set, depth)],
                              [x, y + 1, z, Escanner(x, y+1, z, path_set, depth)],
                              [x, y - 1, z, Escanner(x, y-1, z, path_set, depth)],
                              [x, y, z + 1, Escanner(x, y, z+1, path_set, depth)],
                              [x, y, z - 1, Escanner(x, y, z-1, path_set, depth)]]
            random.shuffle(possible_moves) # initial shuffle to ensure randomness
            possible_moves = BoltzE(possible_moves,W) # shuffles based on energy probabilities, remove this to get SAW
            stack[-1] = (x, y, z, step_index + 1, possible_moves)
            stack.append(
                [possible_moves[step_index][0], possible_moves[step_index][1], possible_moves[step_index][2], 0,
                 possible_moves])
            xhist[index][len(path)-1] = x # add to an arr which keeps the values
            yhist[index][len(path)-1] = y
            zhist[index][len(path)-1] = z
            RGhistory[index][len(path)-1] = RGcalc(path)
        # it has dawned upon me that its better to just pop each try from the list instead of working with the index
        # this way its much easier to keep track of its length and movement. oh well, if someone reads this, you can easily implement it yourself, but the code works for now
        if step_index > 0 and step_index < len(possible_moves):  # in here no shuffling occurs, means we try another step
            stack[-1] = (x, y, z, step_index + 1, possible_moves)
            stack.append(
                [possible_moves[step_index][0], possible_moves[step_index][1], possible_moves[step_index][2], 0,
                 possible_moves])

        if len(path) >= length:  # check if we finished the path
            # MC equilibration to reduce kinetic growth bias
            if USE_MC:
                if W > 0:
                    path, regrow_acc, flip_acc = mc_equilibrate_collapsed(path, W)
                    _regrow_len = max(5, len(path) // 20)
                    print(f"MC equilibration (collapsed): {regrow_acc}/{min(len(path),2000)} regrowth accepted ({_regrow_len} monomers/attempt), {flip_acc}/{5*len(path)} flips accepted")
                else:
                    path, pivot_acc, flip_acc = mc_equilibrate(path, W)
                    print(f"MC equilibration (SAW): {pivot_acc} pivots, {flip_acc} flips accepted")
                path_set = set(path)
            # Recompute positions and Rg from equilibrated path
            for ni in range(len(path)):
                xhist[index][ni] = path[ni][0]
                yhist[index][ni] = path[ni][1]
                zhist[index][ni] = path[ni][2]
                RGhistory[index][ni] = RGcalc(path[:ni+1])
            df = box_counting_sets_method(path,boxlist,samples,df_dict,index)
         #   max_deviation = 0.09
         #   ddf = df - 2.7
         #   if ddf > max_deviation:
         #       return 0
         #   if 2.7 > df:
         #       return 0
            paths_dir = os.path.join(OUTPUT_DIR, 'paths') if OUTPUT_DIR else None
            path_export(path, folder=paths_dir, index=index)
            print("Starting position:", path[0], "Ending position:", path[-1])
            #printfunc(path) # this prints the path
            my_contact_probs(path,conthistory,samples,df_dict,index)
            R_values = mean_3D_singular(len(path), xhist[index], yhist[index], zhist[index])
            individual_df_calculation(path, R_values, RGhistory[index], df_dict, index)
           # contact_matrix_func(contact_matrix_avg,samples,path,0,W)
            if USE_SPECTRAL:
                dsfinder(path,path_set,dslist,samples,msdlist,euclist,toplist,dmin_dict,df)
            return 1

        if step_index >= len(possible_moves): # if we tried all available moves
            if path: # in testing this fixed issues when it got stuck on the first 1 / 2 steps, shouldn't really happen in real runs
                path.pop()
                path_set.remove((x,y,z))
            if stack: # if steps remained
                x, y, z, step_index, possible_moves = stack[-1]
            else:
                return 0 # should technically never reach this, but reaches it when you limit the backtracking
            if step_index < len(possible_moves):
                x, y, z = possible_moves[step_index][0], possible_moves[step_index][1], possible_moves[step_index][2]
            stack[-1] = (x, y, z, step_index, possible_moves) # go back a step
          #  print('backtracking')
            backtracker += 1
            if backtracker > 10000: # sometimes it gets stuck and backtracks a lot, so its better to just start another run
              print('Too many backtracks')
              return 0


def checkvaliditiy(path):
    """Debug: validate all steps are single lattice moves. Returns sum of |step| values."""
    sum = 0
    for i in range(len(path) - 1):
        sum += abs(path[i][0] + path[i][1] + path[i][2] - (path[i + 1][0] + path[i + 1][1] + path[i + 1][2]))
    return sum


def dupcheck(path):
    """Debug: print any duplicate coordinates in path (self-intersection check)."""
    duplicates = [tup for tup in path if path.count(tup) > 1]
    duplicates = list(set(duplicates))
    print(duplicates)


def mean_3D(N, x_history, y_history, z_history, samples):
    """Sum end-to-end distance R(n) = |r(n)| across all samples. Caller divides by samples."""
    mean = np.zeros(N+1)
    for i in range(len(x_history)):
        for j in range(len(x_history[0])):
            mean[j] += (math.sqrt((x_history[i][j]) ** 2 + (y_history[i][j]) ** 2 + (z_history[i][j]) ** 2))
    return mean

def mean_3D_singular(N, x_history, y_history, z_history):
    """Compute end-to-end distance R(n) = |r(n)| for a single sample at each monomer index."""
    mean = np.zeros(N+1)
    for i in range(len(x_history)):
            mean[i] += (math.sqrt((x_history[i]) ** 2 + (y_history[i]) ** 2 + (z_history[i]) ** 2))
    return mean

def SAWR(length, counter, xhist, yhist, zhist, index,W,conthistory,max_s,RGhistory,dslist,samples,msdlist,euclist,toplist,dmin_dict,boxlist,df_dict,contact_matrix_avg):
    """Grow one Boltzmann SAW sample via SAWiterative, retrying on failure.

    Wrapper that calls SAWiterative in a loop until a chain is successfully
    grown. Tallies step directions in `counter` for isotropy diagnostics.
    All per-sample analysis is performed inside SAWiterative upon success.

    Parameters
    ----------
    length : int
        Target chain length N.
    counter : Counter
        Direction frequency counter (isotropy check).
    xhist, yhist, zhist : 2D np.ndarray
        Coordinate histories (passed through).
    index : int
        Current sample number.
    W : float
        Boltzmann weight.
    [remaining params]
        All passed through to SAWiterative unchanged.
    """
    x = y = z = 0 # initiates starting position, has no real meaning
    SAWstart = [x, y, z] # i used this when it was constricted into an array
    arr = []
    path = []
    if SAWiterative(path, length, x, y, z, xhist, yhist, zhist, index,W,conthistory,max_s,RGhistory,dslist,samples,msdlist,euclist,toplist, dmin_dict,boxlist,df_dict,contact_matrix_avg) == 1:
        print("Path found!")
        for i in range(1, len(path)):
            dx = path[i][0] - path[i - 1][0]
            dy = path[i][1] - path[i - 1][1]
            dz = path[i][2] - path[i - 1][2]
            counter[(dx, dy, dz)] += 1
    else: # useless loop, can do it instead of the if
        print("No SAW found, retrying")
        while SAWiterative([], length, x, y, z, xhist, yhist, zhist, index,W,conthistory,max_s,RGhistory,dslist,samples,msdlist,euclist,toplist, dmin_dict,boxlist,df_dict,contact_matrix_avg) == 0:
            print("No SAW found, retrying")




# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  STATISTICS, ERROR ANALYSIS & RESULTS AGGREGATION                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def graphprinter(dataset1, length, choice, name, W, fit_start=None, fit_end=None):
    """Plot mean Rg(N) in log-log space, fit Flory exponent nu.

    Fits log10(Rg) vs log10(N) via linear regression on the range
    [fit_start, fit_end] (default: N >= 50). Saves to 'gyration_radius.png'.

    Returns the fitted slope nu.
    """
    if choice == 1:
        dataset1 = dataset1[1:]
        logdataset1 = np.log10(dataset1)
        N_list = []
        for i in range(length-1):
            N_list.append(i+1)
        log_N = np.log10(N_list)
        length -= 1
        # Fit range: defaults to [50, end]; caller can override both endpoints
        fit_start_gp = fit_start if fit_start is not None else min(50, length // 5)
        fit_end_gp   = fit_end   if fit_end   is not None else length
        slopef, intercept, r_value, _, std_err = stats.linregress(
            log_N[fit_start_gp:fit_end_gp], logdataset1[fit_start_gp:fit_end_gp])
        ddf = abs(1/(slopef**2))*std_err

        _pub_style()
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.loglog(N_list, dataset1, '-', color='#2166ac', linewidth=2,
                  label='$R_G(N)$ data')
        fitted_line = [10**(slopef * math.log10(x) + intercept) for x in range(fit_start_gp + 1, fit_end_gp)]
        ax.plot(range(fit_start_gp + 1, fit_end_gp), fitted_line, '-',
                color='#b2182b', linewidth=2.5,
                label=f'Fit (N $\\geq$ {fit_start_gp+1}): $\\nu$ = {slopef:.3f} ± {std_err:.3f}\n$R^2$ = {r_value**2:.3f}')
        ax.set_xlabel('Subchain length $N$ [monomers]')
        if name == 'RG':
            ax.set_ylabel('Radius of Gyration $R_G$ [lattice units]')
        else:
            ax.set_ylabel(name)
        ax.set_title(f'$R_G$ Scaling:  $\\nu$ = {slopef:.3f} ± {std_err:.3f},  '
                     f'$d_f$ = {1/slopef:.3f} ± {ddf:.3f}')
        ax.legend(frameon=True, fancybox=True)
        ax.tick_params(which='both', direction='in', top=True, right=True)
        fig.tight_layout()
        if OUTPUT_DIR:
            fig.savefig(os.path.join(OUTPUT_DIR, 'gyration_radius.png'))
        plt.close('all')
        return slopef
    else:
        slopef, intercept = np.polyfit(length, dataset1, 1)
        fitted_line = [10**(slopef * math.log10(x) + intercept) for x in range(1, length)]
        plt.plot(range(1, length), fitted_line, 'r--', label=f'Linear fit: slope = {slopef:.4f}')
        plt.plot(range(length + 1), dataset1)
        plt.xlabel('N')
        plt.ylabel(name)
        plt.title(f'nu = {slopef:.3f}, df = {1/slopef:.3f}, {name} calcs for N={length}, W={W} ')
        plt.close('all')
        return slopef


def mean_variance(samples,df_dict, name,avg_value):
    """Bessel-corrected sample variance of df_dict[i][name] around avg_value."""
    variance = 0
    for i in range(samples):
        variance += (avg_value - df_dict[i][name])**2
    if samples > 1:
        variance /= (samples - 1)
    else:
        return 0
    return variance

def individual_variance(samples,df_dict,name):
    """Mean of squared per-sample fit errors for error propagation."""
    variance = 0
    for i in range(samples):
        variance += df_dict[i][name]**2
    variance /= samples
    return variance

def final_error_calc(samples,df_dict,err_name, value_name,avg_value):
    """Combined error from sample variance and per-fit regression errors.

    error = sqrt(var_between / samples + mean(sigma_i^2)).
    For a single sample, returns the raw regression error.
    """
    if samples == 1:
        return df_dict[0][err_name]
    variance_sample = mean_variance(samples,df_dict, value_name,avg_value)
    variance_individual = individual_variance(samples,df_dict,err_name)
    final_error = np.sqrt(variance_sample/samples + variance_individual)
    return final_error


def within_range_check(R_df, RG_df, Box_df, Con_df, R_err, RG_err, Box_err, Con_err):
    """Check which d_f estimates (R, Rg, Contact) overlap with box-counting error bars.

    Returns (valid_names, nonvalid_names).
    """
    upper_bound = Box_df + Box_err
    lower_bound = Box_df - Box_err
    valid_range = upper_bound - lower_bound
    if valid_range == 0:
        valid_range = 1e-10
    valid = []
    nonvalid = []
    df_arr = [R_df, RG_df, Con_df]
    err_arr = [R_err, RG_err, Con_err]
    name_arr = ["R", "RG", "Contact"]
    for i in range(len(df_arr)):
        df_upper = df_arr[i] + err_arr[i]
        df_lower = df_arr[i] -err_arr[i]
        df_up_norm = (df_upper - lower_bound)/valid_range
        df_low_norm = (df_lower - lower_bound)/valid_range
        if ((0 <= df_up_norm and df_up_norm <= 1) or
                (0 <= df_low_norm and df_low_norm <= 1) or
                (df_low_norm <= 0 and df_up_norm >= 1)):
            valid.append(name_arr[i])
        else:
            nonvalid.append(name_arr[i])
    return valid, nonvalid



def fractal_dimension_analysis(samples,df_dict, W, length):
    """Aggregate d_f from four methods across all samples.

    For each method (R scaling, Rg scaling, box counting, contact probability):
    averages d_f, computes combined error, checks cross-method consistency.
    Produces a publication-quality summary table (summary_table.png) and
    machine-readable results.txt.

    Parameters
    ----------
    samples : int
        Number of independent chain samples.
    df_dict : list of dict
        Per-sample d_f results from all four methods.
    W : float
        Boltzmann weight (for labeling).
    length : int
        Chain length N (for labeling).

    Returns
    -------
    float
        Mean box-counting fractal dimension.
    """
    avg_df_R = 0
    avg_df_RG = 0
    avg_df_Box = 0
    avg_df_Con = 0
    for i in range(samples):
        avg_df_R += df_dict[i]['R_df']
        avg_df_RG += df_dict[i]['RG_df']
        avg_df_Box += df_dict[i]['Box_df']
        avg_df_Con += df_dict[i]['Con_df']
    avg_df_R = avg_df_R / samples
    avg_df_RG = avg_df_RG / samples
    avg_df_Box = avg_df_Box / samples
    avg_df_Con = avg_df_Con / samples
    final_R_error = final_error_calc(samples,df_dict,'R_err', 'R_df',avg_df_R)
    final_RG_error = final_error_calc(samples,df_dict,'RG_err', 'RG_df',avg_df_RG)
    final_Box_error = final_error_calc(samples,df_dict,'Box_err', 'Box_df',avg_df_Box)
    final_Con_error = final_error_calc(samples,df_dict,'Con_err', 'Con_df',avg_df_Con)
    data = {
        "Measurement": ["Box Counting", "R", "RG","Contact Probabilities"],
        "df": [avg_df_Box, avg_df_R, avg_df_RG, avg_df_Con],
        "Standard Error": [final_Box_error, final_R_error, final_RG_error, final_Con_error],
        "$\\nu$": [1/v if v else float('nan') for v in [avg_df_Box, avg_df_R, avg_df_RG, avg_df_Con]],
    }
    df = pd.DataFrame(data)
    df = df.round(4)
    valid, nonvalid = within_range_check(avg_df_R, avg_df_RG, avg_df_Box, avg_df_Con, final_R_error, final_RG_error, final_Box_error, final_Con_error)

    if OUTPUT_DIR:
        n_sub = df_dict[0].get('RG_fit_pts', length)
        n_con_bins = df_dict[0].get('Con_fit_bins', '?')
        n_box_pts = df_dict[0].get('Box_fit_pts', '?')
        # # Write machine-readable results file
        # with open(os.path.join(OUTPUT_DIR, 'results.txt'), 'w') as f:
        #     f.write(f"Fractal Dimension Analysis Results\n")
        #     f.write(f"=" * 40 + "\n")
        #     f.write(f"W               = {W:.4f}\n")
        #     f.write(f"N (chain length)= {length}\n")
        #     f.write(f"Samples         = {samples}\n")
        #     f.write(f"\n")
        #     f.write(f"How scaling is computed:\n")
        #     f.write(f"  R / Rg : subchain scaling within {samples} equilibrated config(s)\n")
        #     f.write(f"           {n_sub} subchain lengths per config (N={length}, fit_start=50)\n")
        #     f.write(f"  Contact: {n_con_bins} log-spaced bins fitted (from {samples} config(s))\n")
        #     f.write(f"  Box    : {n_box_pts} box sizes in fit (from {samples} config(s))\n")
        #     f.write(f"  MC moves equilibrate each config but do NOT add data points.\n")
        #     f.write(f"\n")
        #     f.write(f"Method              d_f        error      nu\n")
        #     f.write(f"-" * 50 + "\n")
        #     f.write(f"Box Counting        {avg_df_Box:8.4f}   {final_Box_error:8.4f}   {1/avg_df_Box if avg_df_Box else float('nan'):8.4f}\n")
        #     f.write(f"End-to-end (R)      {avg_df_R:8.4f}   {final_R_error:8.4f}   {1/avg_df_R if avg_df_R else float('nan'):8.4f}\n")
        #     f.write(f"Gyration (RG)       {avg_df_RG:8.4f}   {final_RG_error:8.4f}   {1/avg_df_RG if avg_df_RG else float('nan'):8.4f}\n")
        #     f.write(f"Contact Prob.       {avg_df_Con:8.4f}   {final_Con_error:8.4f}   {1/avg_df_Con if avg_df_Con else float('nan'):8.4f}\n\n")
        #     f.write(f"Within range of box counting: {valid}\n")
        #     f.write(f"Not within range:             {nonvalid}\n")
    plt.close('all')
    return avg_df_Box




def export_matrix_heatmap(matrix, filename):
    """Save a 2D integer matrix as CSV."""
    np.savetxt(filename, matrix, delimiter=",", fmt="%d")

def import_matrix_heatmap(filename):
    """Load a CSV file as a 2D numpy array."""
    return np.loadtxt(filename, delimiter=",")
def contact_matrix_func(contact_matrix_avg,samples, path, done,W):
    """Accumulate nearest-neighbour contact matrix across samples (unused in active pipeline)."""
    threshold = 1.1  # adjust this based on your model's scale
    if len(path) > 1:
        distances = squareform(pdist(path))
        contact_matrix = (distances < threshold).astype(int)
        contact_matrix_avg += contact_matrix
    if done == 1:
        filename = f'heatmap_{W}_{path[0]}.txt'
        file_path = Path(filename)
        if not file_path.exists():
            length = path[0]
            export_matrix_heatmap((np.zeros((length, length))), filename)

        prev_matrix = import_matrix_heatmap(filename)
        total_matrix = contact_matrix_avg + prev_matrix
        export_matrix_heatmap(total_matrix,filename)

        #  contact_matrix_avg /= samples
      #  np.fill_diagonal(total_matrix, 0)  # Optional: exclude self-contacts
       # vmax = np.max(contact_matrix_avg)
       # contact_matrix_avg = np.where(contact_matrix_avg == vmax, 0, contact_matrix_avg)
        vmax = np.max(total_matrix)
      #  np.fill_diagonal(total_matrix, vmax)
       # np.fill_diagonal(contact_matrix_avg, vmax)  #
        # Visualize
        plt.imshow(contact_matrix_avg, cmap='Reds', interpolation='nearest', vmin=0, vmax=3)
        plt.colorbar(label='Contact Counts')
        plt.title('Chromatin Model Contact Matrix')
        plt.xlabel('Monomer Index')
        plt.ylabel('Monomer Index')
        plt.show()

def seaborn_sample(x_dataset,y_dataset):
    """Plot log-log seaborn jointplot with regression for d_f data (unused diagnostic)."""
    sns.set_theme(style="ticks", context="paper", palette="deep", font_scale=1)
    log_x = np.log10(x_dataset)
    log_y_df = np.log10(y_dataset)

    # Create joint plot with regression
    sns.jointplot(x=log_x, y=log_y_df, kind="reg", height=8, scatter_kws={'s': 50}, line_kws={'color': 'red'})

    # Adjust labels
    plt.xlabel("log(Scale)")
    plt.ylabel("log($d_f$)")
    plt.suptitle("Fractal Dimension with Regression", y=1.02)

    plt.show()

def rghistory_printer(RGhistory, num_samples):
    """Plot all-sample Rg(N) with seaborn regression (diagnostic, superseded by graphprinter)."""
  #  RGhistory = RGhistory[1:]
    RGhistory = RGhistory[:, 1:-1]

    N = len(RGhistory[0])  # Polymer length

    # Generate example Rg data (each sample has an array of length N)

    # Create an array for the x-axis (polymer length)
    N_values = np.arange(1, N + 1)

    # Flatten the data for seaborn
    N_repeated = np.tile(N_values, num_samples)
    Rg_flat = RGhistory.flatten()

    # Convert to DataFrame for easier plotting with seaborn
    df = pd.DataFrame({"N": N_repeated, "Rg": Rg_flat})
    slope, intercept, r_value, p_value, std_err = linregress(np.log10(N_repeated), np.log10(Rg_flat))
    df_log = pd.DataFrame({"log_x": np.log10(N_repeated), "log_y": np.log10(Rg_flat)})
    print(f"nu = {slope:.4f}")
    ddf = abs(1/(slope**2))*std_err


    # Plot scatter plot with seaborn
    fracdim = 1/slope
    plt.figure(figsize=(8, 6))
   # sns.lmplot(data=df, x="N", y="Rg", height=6, aspect=1.2, scatter_kws={'s': 50}, line_kws={'color': 'red'})
   # sns.scatterplot(data=df_log, x="log_x", y="log_y", sizes ="size" ,alpha=0.01)
   # cmap = sns.cubehelix_palette(rot=-.2, as_cmap=True)
    #g = sns.relplot(data=df_log, x="log_x", y="log_y", sizes=(10, 200),palette=cmap)
    #plt.xscale("log")
    #plt.yscale("log")
    sns.regplot(data=df_log, x="log_x", y="log_y", line_kws={"color": "red"},scatter_kws={'s': 1, 'alpha':0.01}, ci = 95, truncate=False)
    #sns.kdeplot(data = df_log, x="log_x", y="log_y", cmap="Blues", fill=True)
    #sns.scatterplot(data=df_log, x="log_x", y="log_y", s=5, color=".15")
   # sns.histplot(data=df_log, x="log_x", y="log_y", bins=50, pthresh=.1, cmap="mako")
  #  sns.kdeplot(data=df_log, x="log_x", y="log_y", levels=5, color="w", linewidths=1)

    plt.xlabel(" log(N)")
    plt.ylabel("log($R_g$)")
    plt.title(f"$d_f$ = {fracdim:.4f} ± {ddf:.3f} ")
    plt.show()




def center_of_mass(path):
    """Return the (x, y, z) center of mass of the polymer chain."""
    x = sum(p[0] for p in path) / len(path)
    y = sum(p[1] for p in path) / len(path)
    z = sum(p[2] for p in path) / len(path)
    return (x, y, z)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN SIMULATION ENTRY POINT                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def radiusavg(func, length, W, samples=100):
    """Main simulation entry point: grow chains, analyse, and produce paper figures.

    Pipeline:
    1. Creates a descriptive output directory (N{length}_W{W}_S{samples}_{timestamp}).
    2. Grows `samples` independent Boltzmann SAW chains
       of length `length` at interaction strength W.
    3. Per-sample: box counting d_f, contact probability d_f, subchain R/Rg
       scaling d_f, path export.
    4. Ensemble: averaged Rg(N) + Flory exponent, fractal_dimension_analysis
       summary table, results.txt.

    Parameters
    ----------
    func : callable
        Chain generator function, typically SAWR.
    length : int
        Chain length (number of monomers).
    W : float
        Boltzmann weight (0 = SAW, >0 = collapsed).
    samples : int
        Number of independent configurations to generate (default 100).

    Returns
    -------
    float
        Contact-probability fractal dimension (Gaussian kernel method).
    """
    _setup_output_dir(length=length, W=W, samples=samples)
    print(f"Output directory: {OUTPUT_DIR}")
    Wlist = [W]
    dir_counter = Counter()
    starttime = time.time()
    _pub_style()
    pathlist = []
    contact_matrix_avg = np.zeros((length, length))
    dslist = []
    msdlist = []
    euclist = []
    toplist = []
    boxlist = []
    conthistory = []
    dmin_dict = defaultdict(WelfordAccumulator)
    df_dict = [{"R_df": 0, "R_err": 0, "RG_df": 0, "RG_err": 0, "Con_df": 0, "Con_err": 0, "Box_df": 0, "Box_err": 0, "Con_Final": 0} for _ in range(samples)]
    df_dict_debug = {"R": 0, "RG": 0}
    max_s = int(length)
    for j in range(len(Wlist)):
     xhist = np.zeros((samples, length + 1))
     yhist = np.zeros((samples, length + 1))
     zhist = np.zeros((samples, length + 1))
     RGhistory = np.zeros((samples, length + 1))
     RG_welford = [WelfordAccumulator() for _ in range(length + 1)]
     for i in range(samples):
         func(length, dir_counter, xhist, yhist, zhist, i,Wlist[j],conthistory,max_s,RGhistory,dslist,samples,msdlist,euclist,toplist,dmin_dict,boxlist,df_dict,contact_matrix_avg)
         print('Run number:', i+1)
         for n in range(length + 1):
             RG_welford[n].update(RGhistory[i, n])
     mean = mean_3D(length, xhist, yhist, zhist, samples)
     mean = mean/samples
     mean = mean[:-1]
     RGmean = np.mean(RGhistory, axis = 0)
     RGmean = RGmean[:-1]
     graphprinter(RGmean,length,1,'RG', Wlist[j])
     _ = fractal_dimension_analysis(samples, df_dict,Wlist[j],length)
     gauss_df = df_dict[0]["Con_Final"]
     n_sub = df_dict[0].get("RG_fit_pts", length)
     n_con_bins = df_dict[0].get("Con_fit_bins", "?")
     n_box_pts = df_dict[0].get("Box_fit_pts", "?")
     endtime = time.time()
     print(f'\n{"="*60}')
     print(f'Results  (W = {Wlist[j]}, N = {length}, samples = {samples})')
     print(f'{"="*60}')
     print(f'  Box counting d_f  = {df_dict[0]["Box_df"]:.4f} \u00b1 {df_dict[0]["Box_err"]:.4f}  ({n_box_pts} box sizes in fit)')
     print(f'  End-to-end   d_f  = {df_dict[0]["R_df"]:.4f} \u00b1 {df_dict[0]["R_err"]:.4f}  ({n_sub} subchain lengths)')
     print(f'  Gyration     d_f  = {df_dict[0]["RG_df"]:.4f} \u00b1 {df_dict[0]["RG_err"]:.4f}  ({n_sub} subchain lengths)')
     print(f'  Contact prob d_f  = {df_dict[0]["Con_df"]:.4f} \u00b1 {df_dict[0]["Con_err"]:.4f}  ({n_con_bins} log bins in fit)')
     print(f'  Contact final d_f = {gauss_df:.4f}')
     print(f'')
     mc_label = "DFS ensemble only (USE_MC=False)" if not USE_MC else "DFS + MC equilibration per config"
     print(f'  Sampling: {mc_label} — {samples} independent config(s).')
     print(f'{"="*60}')
     print(f'Total time: {endtime - starttime:.2f} seconds')
     print(f'All plots saved to: {OUTPUT_DIR}')
     return gauss_df

#radiusavg(SAWR, 10000, 4.2)



# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  OFFLINE RE-ANALYSIS & ALTERNATIVE ENTRY POINTS                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def analyze_paths_folder(paths_folder, W=4.2, rg_fit_start=49, rg_fit_end=None):
    """Re-analyze previously saved chain configurations from a paths/ folder.

    Loads path_0.txt, path_1.txt, ... and re-runs the full analysis pipeline
    (box counting, contact probability, subchain Rg/R scaling, fractal_dimension_analysis).
    Uses O(N) incremental Rg calculation.

    Parameters
    ----------
    paths_folder : str
        Path to folder containing path_*.txt files.
    W : float
        Boltzmann weight (for labeling).
    rg_fit_start : int
        Start index for Rg fit (default 49).
    rg_fit_end : int or None
        End index for Rg fit (default: use all).

    Returns
    -------
    float
        Contact-probability d_f (same as radiusavg).
    """
    """Load all path_*.txt files from a folder and run the full fractal dimension
    analysis (box counting, contact probability, Rg / R subchain scaling) on them,
    saving results to a new timestamped output folder.

    Parameters
    ----------
    paths_folder : str
        Path to a folder containing path_0.txt, path_1.txt, ... as written by
        path_export(). E.g. r'data_used_in_paper\\W_0.45\\paths'.
    W : float
        The W value used when generating the paths (only affects labels/results.txt).
    """
    global OUTPUT_DIR
    # Save into the parent results folder (one level above the paths/ subfolder)
    OUTPUT_DIR = os.path.dirname(os.path.abspath(paths_folder))
    import glob

    # ── 1. Load paths ─────────────────────────────────────────────────────────
    path_files = sorted(
        glob.glob(os.path.join(paths_folder, '*.txt'))
    )  # alphabetical sort — works with any filename convention
    if not path_files:
        raise FileNotFoundError(f"No .txt files found in: {paths_folder}")

    paths = []
    for pf in path_files:
        with open(pf) as fh:
            coords = [tuple(int(v) for v in line.split()) for line in fh if line.strip()]
        paths.append(coords)

    samples = len(paths)
    length  = len(paths[0])   # N inferred from first file
    print(f"Loaded {samples} paths of length {length} from: {paths_folder}")

    # ── 2. Point output at the parent results folder ─────────────────────────
    print(f"Output directory: {OUTPUT_DIR}")
    _pub_style()

    # ── 3. Allocate the same data structures as radiusavg ─────────────────────
    df_dict = [
        {"R_df": 0, "R_err": 0, "RG_df": 0, "RG_err": 0,
         "Con_df": 0, "Con_err": 0, "Box_df": 0, "Box_err": 0, "Con_Final": 0}
        for _ in range(samples)
    ]
    xhist    = np.zeros((samples, length + 1))
    yhist    = np.zeros((samples, length + 1))
    zhist    = np.zeros((samples, length + 1))
    RGhistory = np.zeros((samples, length + 1))
    boxlist      = []
    conthistory  = []

    # ── 4. Per-path analysis ───────────────────────────────────────────────────
    for index, path in enumerate(paths):
        # Vectorised position fill — O(N)
        arr = np.array(path, dtype=float)   # shape (N, 3)
        xhist[index, :length] = arr[:, 0]
        yhist[index, :length] = arr[:, 1]
        zhist[index, :length] = arr[:, 2]

        # Incremental Rg(k) — O(N) instead of the O(N²) repeated RGcalc calls.
        # Uses the identity: Rg²(k) = mean(|r|²) - |mean(r)|²
        sum_r  = np.zeros(3)
        sum_r2 = 0.0
        for ni in range(length):
            rx, ry, rz = arr[ni]
            sum_r  += arr[ni]
            sum_r2 += rx*rx + ry*ry + rz*rz
            k1 = ni + 1
            mean_r2 = sum_r2 / k1
            cm = sum_r / k1
            rg2 = mean_r2 - (cm[0]**2 + cm[1]**2 + cm[2]**2)
            RGhistory[index][ni] = math.sqrt(max(rg2, 0.0))

        box_counting_sets_method(path, boxlist, samples, df_dict, index)
        my_contact_probs(path, conthistory, samples, df_dict, index)
        R_values = mean_3D_singular(length, xhist[index], yhist[index], zhist[index])
        individual_df_calculation(path, R_values, RGhistory[index], df_dict, index)
        print(f"  Processed path {index + 1}/{samples}")

    # ── 5. Final averaged analysis + plots ────────────────────────────────────
    RGmean = np.mean(RGhistory, axis=0)[:-1]   # average across samples, drop trailing zero
    graphprinter(RGmean, length, 1, 'RG', W,
                 fit_start=rg_fit_start, fit_end=rg_fit_end)
    _ = fractal_dimension_analysis(samples, df_dict, W, length)

    n_sub      = df_dict[0].get("RG_fit_pts", length)
    n_con_bins = df_dict[0].get("Con_fit_bins", "?")
    n_box_pts  = df_dict[0].get("Box_fit_pts", "?")
    gauss_df   = df_dict[0]["Con_Final"]

    print(f'\n{"=" * 60}')
    print(f'Results  (W = {W}, N = {length}, samples = {samples})')
    print(f'{"=" * 60}')
    print(f'  Box counting d_f  = {df_dict[0]["Box_df"]:.4f} \u00b1 {df_dict[0]["Box_err"]:.4f}  ({n_box_pts} box sizes in fit)')
    print(f'  End-to-end   d_f  = {df_dict[0]["R_df"]:.4f} \u00b1 {df_dict[0]["R_err"]:.4f}  ({n_sub} subchain lengths)')
    print(f'  Gyration     d_f  = {df_dict[0]["RG_df"]:.4f} \u00b1 {df_dict[0]["RG_err"]:.4f}  ({n_sub} subchain lengths)')
    print(f'  Contact prob d_f  = {df_dict[0]["Con_df"]:.4f} \u00b1 {df_dict[0]["Con_err"]:.4f}  ({n_con_bins} log bins in fit)')
    print(f'  Contact final d_f = {gauss_df:.4f}')
    print(f'{"=" * 60}')
    print(f'All plots saved to: {OUTPUT_DIR}')
    return gauss_df

# To re-analyse a saved paths folder, uncomment and edit the line below:
# Data folders are in data_used_in_paper/ organized by W value:
#   W=0.00 (SAW):        data_used_in_paper/W_0.00/paths
#   W=0.45:              data_used_in_paper/W_0.45/paths
#   W=4.20 (collapsed):  data_used_in_paper/W_4.20/paths
# analyze_paths_folder(r'data_used_in_paper\W_0.45\paths', W=0.45)


def _grow_chain(N, W):
    """Grow a single chain of length N using the Boltzmann-weighted DFS.
    Returns the path (list of tuples) or None if the growth fails (>10000 backtracks).
    This is a stripped-down copy of the SAWiterative DFS loop with all analysis
    hooks removed so it can be called cheaply inside tight loops."""
    depth = 1
    path = []
    path_set = set()
    backtracker = 0
    sx, sy, sz = 0, 0, 0
    possible_moves = [[sx+1,sy,sz,0],[sx-1,sy,sz,0],[sx,sy+1,sz,0],
                      [sx,sy-1,sz,0],[sx,sy,sz+1,0],[sx,sy,sz-1,0]]
    random.shuffle(possible_moves)
    stack = [[sx, sy, sz, 0, possible_moves]]

    while stack:
        x, y, z, step_index, possible_moves = stack[-1]

        if (x, y, z) in path_set or step_index == 6:
            if len(stack) > 1:
                stack.pop()
            x, y, z, step_index, possible_moves = stack[-1]

        if step_index == 0:
            path.append((x, y, z))
            path_set.add((x, y, z))
            possible_moves = [
                [x+1,y,z, Escanner(x+1,y,z,path_set,depth)],
                [x-1,y,z, Escanner(x-1,y,z,path_set,depth)],
                [x,y+1,z, Escanner(x,y+1,z,path_set,depth)],
                [x,y-1,z, Escanner(x,y-1,z,path_set,depth)],
                [x,y,z+1, Escanner(x,y,z+1,path_set,depth)],
                [x,y,z-1, Escanner(x,y,z-1,path_set,depth)],
            ]
            random.shuffle(possible_moves)
            possible_moves = BoltzE(possible_moves, W)
            stack[-1] = (x, y, z, step_index + 1, possible_moves)
            stack.append([possible_moves[step_index][0],
                          possible_moves[step_index][1],
                          possible_moves[step_index][2], 0, possible_moves])

        if 0 < step_index < len(possible_moves):
            stack[-1] = (x, y, z, step_index + 1, possible_moves)
            stack.append([possible_moves[step_index][0],
                          possible_moves[step_index][1],
                          possible_moves[step_index][2], 0, possible_moves])

        if len(path) >= N:
            return path   # done — return without any analysis

        if step_index >= len(possible_moves):
            if path:
                path.pop()
                path_set.discard((x, y, z))
            if stack:
                x, y, z, step_index, possible_moves = stack[-1]
            else:
                return None
            if step_index < len(possible_moves):
                x, y, z = possible_moves[step_index][0], possible_moves[step_index][1], possible_moves[step_index][2]
            stack[-1] = (x, y, z, step_index, possible_moves)
            backtracker += 1
            if backtracker > 10000:
                return None
    return None


def rg_scaling_ensemble(N_list, samples_per_N, W):
    """Measure d_f via Rg scaling using an ensemble of independently grown chains
    at each length, rather than subchains of a single long chain.

    For each N in N_list, grows `samples_per_N` independent chains and computes
    the mean full-chain Rg.  Fits log<Rg> vs log(N) to extract nu = 1/d_f.
    All output is saved to a dedicated 'rg_ensemble_TIMESTAMP' folder.

    Parameters
    ----------
    N_list       : list of int  — chain lengths to sample, e.g. [200,500,1000,2000,5000]
    samples_per_N: int          — number of independent chains per length
    W            : float        — interaction strength (same as in radiusavg)
    """
    global OUTPUT_DIR

    # ── dedicated output folder ───────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ensemble_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                f"rg_ensemble_{timestamp}")
    os.makedirs(ensemble_dir, exist_ok=True)
    OUTPUT_DIR = ensemble_dir          # direct any stray saves here too
    print(f"rg_scaling_ensemble: output → {ensemble_dir}")
    _pub_style()

    start_time = time.time()
    N_arr  = []
    Rg_arr = []

    for N in sorted(N_list):
        rg_samples = []
        attempts = 0
        while len(rg_samples) < samples_per_N:
            attempts += 1
            path = _grow_chain(N, W)
            if path is None:
                continue                     # rare failure, just retry
            rg_samples.append(RGcalc(path))
        mean_rg = np.mean(rg_samples)
        std_rg  = np.std(rg_samples) / math.sqrt(samples_per_N)
        N_arr.append(N)
        Rg_arr.append(mean_rg)
        print(f"  N={N:6d}  <Rg>={mean_rg:.3f} ± {std_rg:.3f}  ({attempts} attempts for {samples_per_N} samples)")

    N_arr  = np.array(N_arr,  dtype=float)
    Rg_arr = np.array(Rg_arr, dtype=float)

    log_N  = np.log10(N_arr)
    log_Rg = np.log10(Rg_arr)

    # fit across all N values
    slope, intercept, r_value, _, std_err = stats.linregress(log_N, log_Rg)
    nu  = slope
    df  = 1.0 / slope
    ddf = abs(1.0 / slope**2) * std_err

    # ── plot ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.loglog(N_arr, Rg_arr, 'o', color='#2166ac', markersize=8,
              markeredgecolor='black', markeredgewidth=0.7, label='$\\langle R_g \\rangle$ (ensemble)')
    fit_x = np.logspace(np.log10(N_arr[0]), np.log10(N_arr[-1]), 200)
    ax.loglog(fit_x, 10**intercept * fit_x**slope, '--', color='#b2182b', linewidth=2.5,
              label=f'Fit: $\\nu$ = {nu:.3f} ± {std_err:.3f},  $d_f$ = {df:.3f} ± {ddf:.3f}\n$R^2$ = {r_value**2:.3f}')
    ax.set_xlabel('Chain length $N$ [monomers]')
    ax.set_ylabel('Mean Radius of Gyration $\\langle R_g \\rangle$ [lattice units]')
    ax.set_title(f'Ensemble Rg scaling  (W={W}, {samples_per_N} chains/N)\n'
                 f'$d_f$ = {df:.3f} ± {ddf:.3f}')
    ax.legend(frameon=True, fancybox=True)
    ax.tick_params(which='both', direction='in', top=True, right=True)
    fig.tight_layout()
    fig.savefig(os.path.join(ensemble_dir, 'rg_ensemble_scaling.png'), dpi=150)
    plt.close('all')

    # # ── results text ─────────────────────────────────────────────────────────
    # with open(os.path.join(ensemble_dir, 'results.txt'), 'w') as f:
    #     f.write(f"Ensemble Rg Scaling\n" + "="*40 + "\n")
    #     f.write(f"W = {W},  {samples_per_N} chains per N\n\n")
    #     f.write(f"{'N':>8}   {'<Rg>':>10}\n")
    #     f.write("-"*22 + "\n")
    #     for n, rg in zip(N_arr, Rg_arr):
    #         f.write(f"{int(n):>8}   {rg:>10.4f}\n")
    #     f.write(f"\nFit:  nu = {nu:.4f} +/- {std_err:.4f}   d_f = {df:.4f} +/- {ddf:.4f}   R^2 = {r_value**2:.4f}\n")
    #     f.write(f"Time: {time.time()-start_time:.1f} s\n")

    print(f"\n{'='*50}")
    print(f"Ensemble Rg scaling  (W={W}, {samples_per_N} chains/N)")
    print(f"  nu  = {nu:.4f} \u00b1 {std_err:.4f}")
    print(f"  d_f = {df:.4f} \u00b1 {ddf:.4f}")
    print(f"  R^2 = {r_value**2:.4f}")
    print(f"  Time: {time.time()-start_time:.1f} s")
    print(f"  Saved to: {ensemble_dir}")
    return df

# Example call — runs chains at 7 lengths up to N=10000, 50 samples each:

def repeater():
    """Run 20 independent simulation batches at N=10000, W=4.2 (convenience function)."""
    for i in range(20):
        print(f"Run {i+1}/20")
        radiusavg(SAWR, 10000, 4.2)



def dstester():
    """Diagnostic: load pre-computed eigenvalue and distance data, fit d_min exponent."""
    eigenlist = import_eigenvalues(r"data_used_in_paper\msd_eigenvalues\averaged_msd_frequencies_20250602_161154.txt")
    eigenlist = np.array(eigenlist)**2
   # manual_spectal_dim(eigenlist, [], 1, 0.5)
    averaged_L = import_eigenvalues(r"data_used_in_paper\msd_eigenvalues\averaged_L_20250602_161154.txt")
    averaged_R = import_eigenvalues(r"data_used_in_paper\msd_eigenvalues\averaged_R_20250602_161154.txt")

    window_size = int(10 ** (0.912 * np.log10(10000) - 2.1))
    plt.figure(figsize=(8, 6), dpi=600)
    averaged_R = np.array(averaged_R)
    averaged_L = np.array(averaged_L)
    plt.scatter(averaged_R[0:150], averaged_L[0:150], color='blue', label='Averaged data', marker='o')
    plt.xlabel("Euclidean Distance", fontsize=14)
    plt.ylabel("Topological Distance", fontsize=14)
    plt.title(f"Averaged Topological Distance vs Euclidean for N = {1} and 1 samples")
    #  plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.grid(False)
    plt.tight_layout()
    plt.legend()
    fitting_r_value = 0.998
    # Fit a line to the log-log data to compute slope
    # slope, intercept, r_value, std_err, bin_start, bin_end = gradient_descent_fit(log_r[:30], log_l[:30])
    start, end, best_slope, r_value, std_err, best_intercept = find_linear_region(averaged_R, averaged_L, window_size,
                                                                                  fitting_r_value)
    # plt.axvspan(log_r[start], log_r[end], color='yellow', alpha=0.2,
    #             label=f"Linear Region, R^2 = {r_value**2:.3f}")
    y_fit = 10 ** (best_intercept) * np.array(averaged_R[start:end]) ** best_slope
    # slope, intercept, r_value, p_value, std_err = stats.linregress(log_r, log_l)
    plt.loglog(averaged_R[start:end], y_fit, color='red', linestyle='solid', linewidth=2,
               label=f"Fit: $d_{{\mathrm{{min}}}}$ = {best_slope:.2f} ± {std_err:.3f}, $R^2$ = {r_value ** 2:.3f}")

    # slope, intercept, r_value, p_value, std_err = stats.linregress(log_r, log_l)
    # plt.plot([], [], ' ', label=f"Pearson correlation = {r_value:.3f}")
    plt.legend()
    plt.show()


#dstester()
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MSD POST-PROCESSING & PAPER FIGURE GENERATION                        ║
# ║  Read saved MSD data and produce publication figures.                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def omegacalc(lp):
    """Compute the restoring force scale m*omega^2 from persistence length (diagnostic)."""
    viscosity = Q_(0.3, 'pascal*second')
    b = Q_(30, 'nanometer')
    kB = Q_(1.38*10**(-23), 'joule/kelvin')
    T = Q_(293.15, 'kelvin')
    m_omega_squared = 90*kB*T/(lp)
    print(m_omega_squared.to('piconewton'))


#omegacalc(Q_(100, 'nanometer'))

#tau, _ = tau_zero_calc(Q_(100, 'nanometer'))
#print(tau)
def time_msd_solo(ds_grad=1.2,time_start_ds = 0, time_end_ds = 10000,dl=1.5054, trans=0):
    """Compute time-dependent MSD from imported Rouse eigenmode spectrum.

    Sums thermal, monopole-active, and dipole-active contributions over
    the eigenvalue spectrum imported from file. Produces log-log MSD vs time
    plots for each component and the combined signal.
    """
    if 1 == 1:
        lp = Q_(100, 'nanometer')
        graphing_list = []
        tau_zero = 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bin_count = 55
        eigenlist = import_eigenvalues(r"data_used_in_paper\msd_eigenvalues\averaged_msd_frequencies_20250602_161154.txt")
        newarr = eigenlist[trans:len(eigenlist)]  # trans=0: include translational mode; trans=1: exclude it
        if newarr[0] == None:
            newarr[0] = 0
        bin_count = 80 # 55
        end_exponent = 7
        if trans == 1:
            end_exponent = 6
        start_time_all = 0.01
        end_time_all = (10 ** (end_exponent))  # Example end time # 7 for trans
        start_time = 0.01
        start_time_active = 0.01 # active = dipole 0.6
        end_time_active = (10 ** end_exponent)
        start_time_active_monopole = 0.01 # 0.25 was 0.1
        end_time_active_monopole = (10 ** end_exponent)
        end_time = (10 ** (end_exponent))
        num_steps = 150
        num_steps_all = 150
        times = np.logspace(np.log10(start_time), np.log10(end_time), num=num_steps)
        times_active = np.logspace(np.log10(start_time_active), np.log10(end_time_active), num=num_steps)
        times_active_monopole = np.logspace(np.log10(start_time_active_monopole), np.log10(end_time_active_monopole),
                                            num=num_steps)
        times_all = np.logspace(np.log10(start_time_all), np.log10(end_time_all),
                                            num=num_steps_all)
        dt = np.diff(times)
        dt_active = np.diff(times_active)
        dt_active_monopole = np.diff(times_active_monopole)
        dt_all = np.diff(times_all)

        index_omittance = 0
        N = len(newarr)
        sum_arr = [0] * int(len(times))
        sum_arr_active = [0] * int(len(times_active))
        sum_arr_active_monopole = [0] * int(len(times_active_monopole))
        sum_arr_all = [0] * int(len(times_all))
        i = 0
        tau_coeff, coeff = tau_zero_calc(lp)
        monopole_prefactor = monopole_coeff(tau_coeff, coeff)
        thermal_prefactor = thermal_coeff(lp) # um^2
        thermal_exp_prefactor = 1 # 1 units of 1/t, theoretically should be 6*10^-11
        for t in range(len(times)):
            summ = 0
            for j in range(len(newarr)):
                summ += (thermal_prefactor / (newarr[j] * newarr[j])) * (1 - math.exp(-times[t] * (newarr[j] * newarr[j])))
            sum_arr[i] = summ / N
            i += 1
            t += dt
        i = 0
        sum_arr = np.array(sum_arr)
        times = np.array(times)
        mask = sum_arr > 0
        sum_arr = sum_arr[mask]
        times = times[mask]
        for t in range(len(times_active)):
            summ_active = 0
            for j in range(len(newarr)):
                summ_active += active_dipole_calculation(newarr[0], newarr[j], ds_grad, dl, times_active[t], 'Dipole',monopole_prefactor,tau_coeff.magnitude)
            sum_arr_active[i] = summ_active / N
            #sum_arr_active[i] = sum_arr_active[i]#*2/5 ## we changed this and phi in the active calcs
            # maybe add in the active conditions if == dip then phi = 0.2 else 0.5
            #sum_arr_active[i] += 0.0001
            i += 1
            t += dt_active
        i = 0
        sum_arr_active = np.array(sum_arr_active)
        times_active = np.array(times_active)
        mask = sum_arr_active > 0
        sum_arr_active = sum_arr_active[mask]
        times_active = times_active[mask]
        for t in range(len(times_active_monopole)):
            summ_active_monopole = 0
            for j in range(len(newarr)):
                summ_active_monopole += active_dipole_calculation(newarr[0], newarr[j], ds_grad, dl,
                                                                  times_active_monopole[t], 'Monopole',monopole_prefactor,tau_coeff.magnitude)
            sum_arr_active_monopole[i] = summ_active_monopole / N
          #  sum_arr_active_monopole[i] += 0.0001
            i += 1
            t += dt_active_monopole
        sum_arr_active_monopole = np.array(sum_arr_active_monopole)
        times_active_monopole = np.array(times_active_monopole)
        mask = sum_arr_active_monopole > 0
        sum_arr_active_monopole = sum_arr_active_monopole[mask]
        times_active_monopole = times_active_monopole[mask]
        i = 0
        for t in range(len(times_all)):
            summ_all = 0
            for j in range(len(newarr)):
                summ_all += active_dipole_calculation(newarr[0], newarr[j], ds_grad, dl,
                                                                  times_all[t], 'Monopole',monopole_prefactor,tau_coeff.magnitude)
                summ_all += active_dipole_calculation(newarr[0], newarr[j], ds_grad, dl,
                                                                  times_all[t], 'Dipole',monopole_prefactor,tau_coeff.magnitude)
                summ_all += (thermal_prefactor / (newarr[j] * newarr[j])) * (1 - math.exp(-times_all[t] * (newarr[j] * newarr[j])))
            sum_arr_all[i] = summ_all / N
            i += 1
            t += dt_all

        sum_arr_all = np.array(sum_arr_all)
        times_all = np.array(times_all)
        mask = sum_arr_all > 0
        sum_arr_all = sum_arr_all[mask]
        times_all = times_all[mask]


        time_msd_printing_function(times, sum_arr, bin_count, start_time, end_time, index_omittance, time_start_ds,
                                   1000, ds_grad, 'blue', 'Thermal', tau_zero,graphing_list,lp,trans)
        time_msd_printing_function(times_active, sum_arr_active, bin_count, start_time, end_time_active,
                                   index_omittance,
                                   time_start_ds,
                                   time_end_ds, ds_grad, 'red', 'Active', tau_zero,graphing_list,lp,trans)
        time_msd_printing_function(times_active_monopole, sum_arr_active_monopole, bin_count, start_time,
                                   end_time_active_monopole, index_omittance, 10,
                                   10000, ds_grad, 'orange', 'Monopole', tau_zero,graphing_list,lp,trans)
        time_msd_printing_function(times_all, sum_arr_all, bin_count, start_time_all,
                                   end_time_all, index_omittance, 10,
                                   10000, ds_grad, 'black', 'All', tau_zero,graphing_list,lp,trans)
        print_all_msd(graphing_list,lp)

#time_msd_solo()
def read_columns(filename):
    """Read a 3-column whitespace-delimited text file. Returns (col1, col2, col3)."""
    col1, col2, col3 = [], [], []
    with open(filename, 'r') as file:
        for line in file:
            # Skip empty or whitespace-only lines
            if line.strip():
                parts = line.split()
                if len(parts) == 3:
                    col1.append(float(parts[0]))
                    col2.append(float(parts[1]))
                    col3.append(float(parts[2]))
                else:
                    print(f"Skipping malformed line: {line.strip()}")
    return col1, col2, col3

def read_msd_and_plot():
    """Plot dipole MSD from simulation output files (averages two replicates)."""
    sns.set_theme(style="ticks", context="paper", palette="bright", font_scale=1.2)

   # filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_thermal_position_msd.dat"
    filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd_long.dat"
    filename2 = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd_long1.dat"
    x, y1, y2 = read_columns(filename)
    x2, y12, y22 = read_columns(filename2)
    x = x[:-1]
    y1 = y1[:-1]
    x2 = x2[:-1]
    y12 = y12[:-1]
    y22 = y22[:-1]
    x = np.array(x)
    x2 = np.array(x2)
    y1 = np.array (y1)
    y12 = np.array(y12)
    x = (x+x2)
    x=x/2
    y1 = (y1+y12)
    y1=y1/2


    # Plot
    lp = Q_(100, 'nanometer')
    time_transformation, _ =tau_zero_calc(lp)
    msd_transformation = 1/90 *0.04#0.04
    x = np.array(x)
    y1 = np.array(y1)
    plt.figure(figsize=(10, 6), dpi=300)
    plt.loglog(x*time_transformation, y1*msd_transformation, label='Bead MSD', marker='o')
    start = 18 #18
    end = 38 #38
   # slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(x[start:end]), np.log10(y1[start:end]))
    #fit_y = 10**(intercept) * (x)**slope
    #plt.loglog(x[start:end]*time_transformation, fit_y[start:end]*msd_transformation, '-', color='red',linewidth=3,label=f'$ν$={slope:.3f}, $R^2$={r_value**2:.3f}')

    plt.xlabel('Time (seconds)')
    plt.ylabel('MSD ($µm^2$)')
    plt.title('Log-Log Plot of time vs Bead MSD')
    plt.legend()
    plt.grid(False)

    #  plt.grid(True, which="both", ls="--", lw=0.5)
    plt.tight_layout()
    plt.show()

def read_msd_and_plot_all():
    """Plot combined thermal + monopole + dipole MSD for paper figure.

    Reads simulation MSD output files for each noise component, applies
    physical unit transformations, computes power-law exponents, and
    displays a publication-quality figure with separate data and fit legends.
    """
    sns.set_theme(style="ticks", context="paper", palette="bright", font_scale=1.2)
    from matplotlib.lines import Line2D
    filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd_long.dat"
    filename2 = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd_long1.dat"
    x, y1, y2 = read_columns(filename)
    x2, y12, y22 = read_columns(filename2)
    x = x[:-1]
    y1 = y1[:-1]
    x2 = x2[:-1]
    y12 = y12[:-1]
    y22 = y22[:-1]
    x = np.array(x)
    x2 = np.array(x2)
    y1 = np.array (y1)
    y12 = np.array(y12)
    x = (x+x2)
    x=x/2
    y1 = (y1+y12)
    y1=y1/2
    xdipo = x
    ydipo = y1
    xdipo, ydipo = xdipo[9:-4], ydipo[9:-4]

    filename_thermal = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_thermal_position_msd.dat"
    x1, y1, y2 = read_columns(filename_thermal)
    x1, y1 = x1[:-9],y1[:-9]
    #filename_monopole = "ideal_rouse_mono_position_msd_04.dat"
    filename_monopole = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_mono_position_msd.dat"

    filename_dipole = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd.dat"
    xmono, ymono, y2 = read_columns(filename_monopole)
   # xdipo, ydipo, y2 = read_columns(filename_dipole)
    #xdipo = x
   # ydipo = y1

    # Plot
    lp = Q_(100, 'nanometer')
    time_transformation, _ =tau_zero_calc(lp)
   # msd_transformation = thermal_coeff(lp)/10000
   # msd_transformation /= 0.04
   # time_transformation = 2.94*10**(-2)
   # msd_transformation = 0.25
    #msd_transformation = 0.04
    msd_transformation = 0.01
    msd_transformation_thermal = 1/90 *0.04#0.04
    x1 = np.array(x1)
    xdipo = np.array(xdipo)
    xmono = np.array(xmono)
    xmono = xmono[:-4]
    all_length = len(ymono)
    y1 = np.array(y1)
    ymono = np.array(ymono)
    ymono = ymono*0.4
    ymono=ymono[:all_length-4]
    ydipo = np.array(ydipo)
    thermal_all = y1[0:all_length-4]
    dipole_all = ydipo[0:all_length-4]
    combined_y = (thermal_all)*msd_transformation_thermal + ymono*msd_transformation + dipole_all*msd_transformation

    plt.figure(figsize=(8, 6), dpi=600)
    plt.loglog(xmono*time_transformation, combined_y, label='Combined MSD', marker='^', color = 'black', markersize = 6)
    plt.loglog(x1*time_transformation, y1*msd_transformation_thermal, label='Thermal MSD', marker='o', color = 'blue', markersize = 6)
    plt.loglog(xmono*time_transformation, ymono*msd_transformation, label='Monopole MSD', marker='x', color = 'orange', markersize = 6)
    plt.loglog(xdipo*time_transformation, ydipo*msd_transformation, label='Dipole MSD', marker='*', color = 'red', markersize = 6)

    start = 13 #18
    end = 45 #38
    start_monopole = 18 # 13 for 0.4
    end_monopole = 46 # 43
    slope_monopole, intercept_monopole, r_value_monopole, p_value_monopole, std_err_monopole = stats.linregress(np.log10(xmono[start_monopole:end_monopole]), np.log10(ymono[start_monopole:end_monopole]))
    fit_y_mono = 10**(intercept_monopole) * (x1)**slope_monopole

    start_all = 18
    print(x1[end]*time_transformation)
    end_all = 45
    slope_all, intercept_all, r_all, p_all, std_err_all = stats.linregress(np.log10(xmono[start_all:end_all]), np.log10(combined_y[start_all:end_all]))
    fit_y_all = 10**(intercept_all) * (xmono)**slope_all
    plt.loglog(xmono[start_all:end_all]*time_transformation, fit_y_all[start_all:end_all], '-', color='red',linewidth=2,label=f'$ν$ (Combined) = {slope_all:.3f} ± {std_err_all:.2f}, $R^2$={r_all**2:.3f}')



    plt.loglog(xmono[start_monopole:end_monopole]*time_transformation, fit_y_mono[start_monopole:end_monopole]*msd_transformation, '--', color='red',linewidth=2,label=f'$ν$ (Monopole) = {slope_monopole:.3f} ± {std_err_monopole:.2f}, $R^2$={r_value_monopole**2:.3f}')

    slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(x1[start:end]), np.log10(y1[start:end]))
    fit_y = 10**(intercept) * (x1)**slope
    plt.loglog(x1[start:end]*time_transformation, fit_y[start:end]*msd_transformation_thermal, '-.', color='red',linewidth=2,label=f'$ν$ (Thermal) = {slope:.3f} ± {std_err:.2f}, $R^2$={r_value**2:.3f}')

    plt.xlabel('Time (seconds)', fontsize = 16)
    plt.ylabel('MSD ($µm^2$)', fontsize = 16)
    plt.title('LD Results')
    #plt.legend()
    # --- First legend: Data curves ---
    handles_data = [
        Line2D([], [], marker='^', color='black', linestyle='None', label='Combined MSD'),
        Line2D([], [], marker='o', color='blue', linestyle='None', label='Thermal MSD'),
        Line2D([], [], marker='x', color='orange', linestyle='None', label='Monopole MSD'),
        Line2D([], [], marker='*', color='red', linestyle='None', label='Dipole MSD')
    ]
    legend1 = plt.legend(handles=handles_data, loc='upper left', title="MSD Curves")
    plt.gca().add_artist(legend1)  # Keep this legend active

    # --- Second legend: Fit info ---
    handles_fits = [
        Line2D([], [], color='red', lw=2, linestyle='-',
               label=rf'$ν$ (Combined) = {slope_all:.3f} ± {std_err_all:.2f}, $R^2$={r_all ** 2:.3f}'),
        Line2D([], [], color='red', lw=2, linestyle='--',
               label=rf'$ν$ (Monopole) = {slope_monopole:.3f} ± {std_err_monopole:.2f}, $R^2$={r_value_monopole ** 2:.3f}'),
        Line2D([], [], color='red', lw=2, linestyle='-.',
               label=rf'$ν$ (Thermal) = {slope:.3f} ± {std_err:.2f}, $R^2$={r_value ** 2:.3f}')
    ]
    plt.legend(handles=handles_fits, loc='lower right', title="Fit Parameters")
    plt.grid(False)

    #  plt.grid(True, which="both", ls="--", lw=0.5)
    plt.tight_layout()
    plt.show()


def read_msd_and_plot_all_dirty():
    """Diagnostic version of read_msd_and_plot_all with regime-specific fits."""
    sns.set_theme(style="ticks", context="paper", palette="bright", font_scale=1.2)
    filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd_long.dat"
    filename2 = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd_long1.dat"
    x, y1, y2 = read_columns(filename)
    x2, y12, y22 = read_columns(filename2)
    x = x[:-1]
    y1 = y1[:-1]
    x2 = x2[:-1]
    y12 = y12[:-1]
    y22 = y22[:-1]
    x = np.array(x)
    x2 = np.array(x2)
    y1 = np.array (y1)
    y12 = np.array(y12)
    x = (x+x2)
    x=x/2
    y1 = (y1+y12)
    y1=y1/2
    xdipo = x
    ydipo = y1
    xdipo, ydipo = xdipo[9:-4], ydipo[9:-4]

   # filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_thermal_position_msd.dat"
    filename_thermal = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_thermal_position_msd.dat"
    x1, y1, y2 = read_columns(filename_thermal)
    x1, y1 = x1[:-9],y1[:-9]
    filename_monopole = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_mono_position_msd.dat"
    filename_dipole = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd.dat"
    xmono, ymono, y2 = read_columns(filename_monopole)
   # xdipo, ydipo, y2 = read_columns(filename_dipole)


    # Plot
    lp = Q_(100, 'nanometer')
    time_transformation, _ =tau_zero_calc(lp)
    msd_transformation = 0.01
    msd_transformation_thermal = 1/90 *0.04#0.04
    x1 = np.array(x1)
    xdipo = np.array(xdipo)
    xmono = np.array(xmono)
    y1 = np.array(y1)
    ymono = np.array(ymono)
    ymono = ymono*0.4
    ydipo = np.array(ydipo)
    all_length = len(ymono)
    thermal_all = y1[0:all_length-4]
    dipole_all = ydipo[0:all_length-4]
    ymono = ymono[:-4]
    xmono = xmono[:-4]
    combined_y = (thermal_all)*msd_transformation_thermal + ymono*msd_transformation + dipole_all*msd_transformation
    plt.figure(figsize=(8, 6), dpi=300)
    plt.loglog(xmono*time_transformation, combined_y, label='Combined MSD', marker='^', color = 'black', markersize = 6)
    plt.loglog(x1*time_transformation, y1*msd_transformation_thermal, label='Thermal MSD', marker='o', color = 'blue', markersize = 6)
    plt.loglog(xmono*time_transformation, ymono*msd_transformation, label='Monopole MSD', marker='x', color = 'orange', markersize = 6)
    plt.loglog(xdipo*time_transformation, ydipo*msd_transformation, label='Dipole MSD', marker='*', color = 'red', markersize = 6)

    start = 13 #18
    end = 45 #38
    start_monopole = 18
    end_monopole = 46
    slope_monopole, intercept_monopole, r_value_monopole, p_value_monopole, std_err_monopole = stats.linregress(np.log10(xmono[start_monopole:end_monopole]), np.log10(ymono[start_monopole:end_monopole]))
    fit_y_mono = 10**(intercept_monopole) * (x1)**slope_monopole

  #  plt.loglog(xmono[start_monopole:end_monopole]*time_transformation, fit_y_mono[start_monopole:end_monopole]*msd_transformation, '-', color='black',linewidth=3,label=f'$ν$ (Monopole) = {slope_monopole:.3f} ± {std_err_monopole:.2f}, $R^2$={r_value_monopole**2:.3f}')

    slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(x1[start:end]), np.log10(y1[start:end]))
    fit_y = 10**(intercept) * (x1)**slope
   # plt.loglog(x1[start:end]*time_transformation, fit_y[start:end]*msd_transformation_thermal, '-', color='red',linewidth=3,label=f'$ν$ (Thermal) = {slope:.3f} ± {std_err:.2f}, $R^2$={r_value**2:.3f}')

    start_linear_ther = 0
    end_linear_ther = 10
    slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(x1[start_linear_ther:end_linear_ther]), np.log10(y1[start_linear_ther:end_linear_ther]))
    fit_y = 10**(intercept) * (x1)**slope
    plt.loglog(x1[start_linear_ther:end_linear_ther]*time_transformation, fit_y[start_linear_ther:end_linear_ther]*msd_transformation_thermal, '--', color='green',linewidth=3,label=f'Initial thermal exponent = {slope:.3f} ± {std_err:.2f}, $R^2$={r_value**2:.3f}')

    finals_linear_ther = -5
    final_linear_ther = len(thermal_all)
    slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(x1[finals_linear_ther:final_linear_ther]), np.log10(y1[finals_linear_ther:final_linear_ther]))
    fit_y = 10**(intercept) * (x1)**slope
 #   plt.loglog(x1[finals_linear_ther:final_linear_ther]*time_transformation, fit_y[finals_linear_ther:final_linear_ther]*msd_transformation_thermal, '--', color='green',linewidth=3,label=f'Final thermal exponent = {slope:.3f} ± {std_err:.2f}, $R^2$={r_value**2:.3f}')

    start_linear_mono = 0
    end_linear_mono = 10
    slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(xmono[start_linear_mono:end_linear_mono]), np.log10(ymono[start_linear_mono:end_linear_mono]))
    fit_y_mono = 10**(intercept_monopole) * (xmono)**slope
    plt.loglog(xmono[start_linear_mono:end_linear_mono]*time_transformation, fit_y_mono[start_linear_mono:end_linear_mono]*msd_transformation, '-', color='green',linewidth=3,label=f'Initial monopole exponent = {slope:.3f} ± {std_err:.2f}, $R^2$={r_value**2:.3f}')

    final_mono = -5
    end_final_mono = len(xmono)
    slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(xmono[final_mono:end_final_mono]), np.log10(ymono[final_mono:end_final_mono]))
    fit_y_mono = 10**(intercept) * (xmono)**slope
   # plt.loglog(xmono[final_mono:end_final_mono]*time_transformation, fit_y_mono[final_mono:end_final_mono]*msd_transformation, '-', color='green',linewidth=3,label=f'Final monopole exponent = {slope:.3f} ± {std_err:.2f}, $R^2$={r_value**2:.3f}')





    start_linear_dipo = 0
    end_linear_dipo = 6
    slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(xdipo[start_linear_dipo:end_linear_dipo]),
                                                                   np.log10(ydipo[start_linear_dipo:end_linear_dipo]))
    fit_y_mono = 10 ** (intercept) * (xdipo) ** slope
    plt.loglog(xmono[start_linear_dipo:end_linear_dipo] * time_transformation,
               fit_y_mono[start_linear_dipo:end_linear_dipo] * msd_transformation, '-', color='green', linewidth=3,
               label=f'Initial dipole exponent = {slope:.3f} ± {std_err:.2f}, $R^2$={r_value ** 2:.3f}')
    plt.xlabel('Time (seconds)', fontsize = 14)
    plt.ylabel('MSD ($µm^2$)', fontsize = 14)
    plt.legend()
    plt.grid(False)

    #  plt.grid(True, which="both", ls="--", lw=0.5)
    plt.tight_layout()
    plt.show()

#read_msd_and_plot_all_dirty()
#read_msd_and_plot_all()
#read_msd_and_plot()

def read_msd_and_plot_active():
    """Plot monopole active MSD with power-law fit."""
    sns.set_theme(style="ticks", context="paper", palette="bright", font_scale=1.2)

   # filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_thermal_position_msd.dat"
    filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_mono_position_msd.dat"
    x, y1, y2 = read_columns(filename)

    # Plot
    lp = Q_(100, 'nanometer')
    time_transformation, _ =tau_zero_calc(lp)
    msd_transformation = 0.01

    x = np.array(x)
    y1 = np.array(y1)
    plt.figure(figsize=(10, 6), dpi=300)
    plt.loglog(x*time_transformation, y1*msd_transformation, label='Bead MSD', marker='o')
    start = 20
    end = 45
    slope, intercept, r_value, p_value, std_err = stats.linregress(np.log10(x[start:end]), np.log10(y1[start:end]))
    fit_y = 10**(intercept) * (x)**slope
    plt.loglog(x[start:end]*time_transformation, fit_y[start:end]*msd_transformation, '-', color='red',linewidth=3,label=f'$ν$={slope:.3f}, $R^2$={r_value**2:.3f}')

    plt.xlabel('Time (seconds)')
    plt.ylabel('MSD ($µm^2$)')
    plt.title('Log-Log Plot of time vs Bead MSD')
    plt.legend()
    plt.grid(False)

    plt.tight_layout()
    plt.show()


def read_msd_and_plot_dipole():
    """Plot dipole MSD showing both bead and center-of-mass displacement."""
    sns.set_theme(style="ticks", context="paper", palette="bright", font_scale=1.2)

   # filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_thermal_position_msd.dat"
    filename = r"data_used_in_paper\ideal_rouse_msd\ideal_rouse_dipole_position_msd.dat"
    x, y1, y2 = read_columns(filename)

    # Plot
    lp = Q_(100, 'nanometer')
    time_transformation, _ =tau_zero_calc(lp)
    time_transformation = 1
    msd_transformation = 1
    x = np.array(x)
    y1 = np.array(y1)
    plt.figure(figsize=(10, 6), dpi=300)
    plt.loglog(x*time_transformation, y2*msd_transformation, label='COM', marker='o')
    plt.loglog(x*time_transformation, y1*msd_transformation, label='Bead MSD', marker='o')

    plt.xlabel('Time (seconds)')
    plt.ylabel('MSD ($µm^2$)')
    plt.title('Log-Log Plot of time vs Bead MSD')
    plt.legend()
    plt.grid(False)

    #  plt.grid(True, which="both", ls="--", lw=0.5)
    plt.tight_layout()
    plt.show()

#read_msd_and_plot_active()
#read_msd_and_plot_dipole()

def convert_path_to_connection(path_file, connection_file):
    """Convert adjacency-list path connectivity to fixed-format connection file."""
    with open(path_file, 'r') as infile:
        lines = infile.readlines()

    connection_data = []

    for i, line in enumerate(lines):
        neighbors = list(map(int, line.strip().split()))

        # Skip rows that contain a connection to node 0
        if 0 in neighbors:
            continue

        # Convert to 1-based indexing
        current_connections = [n + 1 for n in neighbors]

        # Pad with zeros to make exactly 3 elements
        padded = current_connections[:3] + [0] * (3 - len(current_connections))
        connection_data.append(padded)

    with open(connection_file, 'w') as outfile:
        for conn in connection_data:
            outfile.write("{:>7}{:>7}{:>7}\n".format(*conn))

#convert_path_to_connection("path_connectivity.txt", "connection.dat")


def objective(W):
    """Objective for Bayesian optimization of W: returns -|d_f - 2.77|."""
    df = radiusavg(SAWR, 10000, W) # 
    error = abs(df - 2.77)
    # Since BayesianOptimization maximizes the function, we return negative error.
    return -error


# Set the bounds for W based on your domain knowledge.
#pbounds = {'W': (3.2, 4.8)}  # adjust the bounds as appropriate

#optimizer = BayesianOptimization(
#    f=objective,
#    pbounds=pbounds,
#    random_state=42,
#)


# Perform the optimization: you can adjust init_points and n_iter based on your needs.
#optimizer.maximize(
#    init_points=20,  # initial random evaluations
#    n_iter=100,  # subsequent iterations
#)

# Report the best found parameter
#best_W = optimizer.max['params']['W']
#best_obj = optimizer.max['target']
#print("Best W found:", best_W)
#print("Objective value (should be close to 0 error):", best_obj)
































#dsfinder(path, path_set, dslist, samples, msdlist, euclist, toplist, dmin_dict, df)


def pathgene(size):
    """Generate a straight-line test path along the x-axis (calibration utility)."""
    path = []
    k = 0
    j = 0
    for i in range(size):
        path.append((i,j,k))
    return path









def normalize_path_calibration(path):
    """
    Normalize a list of (x, y, z) points so that they fit in the unit cube [0,1]^3.
    """
    xs, ys, zs = zip(*path)
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)

    dx = x_max - x_min
    dy = y_max - y_min
    dz = z_max - z_min

    # Avoid division by zero in degenerate cases.
    if dx == 0: dx = 1
    if dy == 0: dy = 1
    if dz == 0: dz = 1

    normalized = [((x - x_min) / dx,
                   (y - y_min) / dy,
                   (z - z_min) / dz) for x, y, z in path]
    return normalized

def box_counting_3d_calibration(path,boxlist,samples):
    """
    Perform 3D box counting on a normalized structure.

    After normalization, the object fits inside [0,1]^3, so the starting box size is L=1.
    The function reduces L by a given factor (default 2) each iteration until L < min_box_size.

    Returns two lists: box sizes (L) and the corresponding count of occupied boxes.
    """
    min_box_size = 1 / 64 # 16 was default
    reduction_factor = 2
    norm_path = normalize_path_calibration(path)
    L = 1.0  # Start with the unit cube.
    sizes = []
    counts = []

    while L >= min_box_size:
        occupied_boxes = set()
        # Determine the expected number of boxes per side at scale L.
        num_boxes = int(1 / L)

        for x, y, z in norm_path:
            # Determine which box the point falls into.
            bx = int(math.floor(x / L))
            by = int(math.floor(y / L))
            bz = int(math.floor(z / L))

            # Clip the index if the coordinate equals 1 exactly.
            bx = min(bx, num_boxes - 1)
            by = min(by, num_boxes - 1)
            bz = min(bz, num_boxes - 1)

            occupied_boxes.add((bx, by, bz))

        sizes.append(L)
        counts.append(len(occupied_boxes))
        L /= reduction_factor  # Reduce box size for the next iteration
    boxlist.append(counts)
    if len(boxlist) == samples:
        counts = list_averager(boxlist)
        df = box_counting_3d_calibration(sizes, counts, regression_range=(0, 4))
        return df
    else:
        return None


def box_matrix_scanner(matrix):
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            for k in range(len(matrix[0][0])):
                if matrix [i][j][k] == 1:
                    return 1


def fractal_dimension(array, max_box_size=None, min_box_size=1, n_samples=20, n_offsets=0, plot=True):
    """Calculates the fractal dimension of a 3D numpy array.

    Args:
        array (np.ndarray): The array to calculate the fractal dimension of.
        max_box_size (int): The largest box size, given as the power of 2 so that
                            2**max_box_size gives the sidelength of the largest box.
        min_box_size (int): The smallest box size, given as the power of 2 so that
                            2**min_box_size gives the sidelength of the smallest box.
                            Default value 1.
        n_samples (int): number of scales to measure over.
        n_offsets (int): number of offsets to search over to find the smallest set N(s) to
                       cover  all voxels>0.
        plot (bool): set to true to see the analytical plot of a calculation.


    """
    # determine the scales to measure on
    if max_box_size == None:
        # default max size is the largest power of 2 that fits in the smallest dimension of the array:
        max_box_size = int(np.floor(np.log2(np.min(array.shape))))
    scales = np.floor(np.logspace(max_box_size, min_box_size, num=n_samples, base=2))
    scales = np.unique(scales)  # remove duplicates that could occur as a result of the floor

    # get the locations of all non-zero pixels
    locs = np.where(array > 0)
    voxels = np.array([(x, y, z) for x, y, z in zip(*locs)])

    # count the minimum amount of boxes touched
    Ns = []
    # loop over all scales
    for scale in scales:
        touched = []
        if n_offsets == 0:
            offsets = [0]
        else:
            offsets = np.linspace(0, scale, n_offsets)
        # search over all offsets
        for offset in offsets:
            bin_edges = [np.arange(0, i, scale) for i in array.shape]
            bin_edges = [np.hstack([0 - offset, x + offset]) for x in bin_edges]
            H1, e = np.histogramdd(voxels, bins=bin_edges)
            touched.append(np.sum(H1 > 0))
        Ns.append(touched)
    Ns = np.array(Ns)

    # From all sets N found, keep the smallest one at each scale
    Ns = Ns.min(axis=1)

    # Only keep scales at which Ns changed
    scales = np.array([np.min(scales[Ns == x]) for x in np.unique(Ns)])

    Ns = np.unique(Ns)
    Ns = Ns[Ns > 0]
    scales = scales[:len(Ns)]
    # perform fit
    coeffs = np.polyfit(np.log(1 / scales), np.log(Ns), 1)

    # make plot
    if plot:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(np.log(1 / scales), np.log(np.unique(Ns)), c="teal", label="Measured ratios")
        ax.set_ylabel("$\log N(\epsilon)$")
        ax.set_xlabel("$\log 1/ \epsilon$")
        fitted_y_vals = np.polyval(coeffs, np.log(1 / scales))
        ax.plot(np.log(1 / scales), fitted_y_vals, "k--", label=f"Fit: {np.round(coeffs[0], 3)}X+{coeffs[1]}")
        ax.legend();
    return (coeffs[0])





import itertools

def menger_sponge(level=3):
    """Generates a Menger sponge fractal as a list of 3D coordinates."""

    def remove_middle(coords):
        """Removes the middle cubes based on Menger sponge rules."""
        filtered = []
        for x, y, z in coords:
            # Check if (x, y, z) is in the middle section
            if any((x // (3 ** i)) % 3 == 1 and
                   (y // (3 ** i)) % 3 == 1 and
                   (z // (3 ** i)) % 3 == 1 for i in range(level)):
                continue  # Remove middle cube
            filtered.append((x, y, z))
        return filtered

    # Start with a single cube at (0,0,0)
    size = 3 ** level  # Total size of the grid
    coords = list(itertools.product(range(size), repeat=3))  # Generate all possible cubes

    # Remove middle sections recursively
    coords = remove_middle(coords)

    # Convert to list of [x, y, z] format
    return np.array(coords).tolist()






# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  VISUALIZATION & CALIBRATION UTILITIES                                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def html_graph_printer():
    """Generate animated 3D HTML visualization of a SAW path using pyecharts."""
    filename = r'data_used_in_paper\calibration\path_coordinates_20250215_130504.txt'
    path = read_path_from_txt(filename)  # Ensure this returns a list of (x, y, z) tuples
    path = path[:1000]
    start = [35,35,35]
    end = [-35,-35,-35]
    timeline = Timeline()

    data2 = []
    data2.append(start)
    data2.append(end)
    scatter3d2 = (
        Scatter3D()
        .add(
            "Points",
            data2,
            xaxis3d_opts=opts.Axis3DOpts(type_="value"),
            yaxis3d_opts=opts.Axis3DOpts(type_="value"),
            zaxis3d_opts=opts.Axis3DOpts(type_="value"),
            itemstyle_opts=opts.ItemStyleOpts(
                color="black",  # Make points black for visibility
                opacity=1,  # Fully visible
            )
        )
    )

    for i in range(1, len(path) + 1):  # Incrementally add more points
        data = path[:i]  # Only take the first i points for each frame

        line3d = (
            Line3D()
            .add(
                "",
                data,
                xaxis3d_opts=opts.Axis3DOpts(type_="value"),
                yaxis3d_opts=opts.Axis3DOpts(type_="value"),
                grid3d_opts=opts.Grid3DOpts(width=100, height=100, depth=100, is_rotate = True, rotate_speed = 50),
            )
            .set_global_opts(
                visualmap_opts=opts.VisualMapOpts(
                    dimension=2,
                    max_=30,
                    min_=0,
                    range_color=[
                        "#313695",
                        "#4575b4",
                        "#74add1",
                        "#abd9e9",
                        "#e0f3f8",
                        "#ffffbf",
                        "#fee090",
                        "#fdae61",
                        "#f46d43",
                        "#d73027",
                        "#a50026",
                    ],
                )
            )
        )

        scatter3d = (
            Scatter3D()
            .add(
                "Points",
                data,
                xaxis3d_opts=opts.Axis3DOpts(type_="value"),
                yaxis3d_opts=opts.Axis3DOpts(type_="value"),
                zaxis3d_opts=opts.Axis3DOpts(type_="value"),
                itemstyle_opts=opts.ItemStyleOpts(
                    color="black",  # Make points black for visibility
                    opacity=1,  # Fully visible
                ),
            )
        )


        grid = (
            Grid()
            .add(line3d, grid_opts=opts.GridOpts())
            .add(scatter3d, grid_opts=opts.GridOpts())
            .add(scatter3d2, grid_opts=opts.GridOpts())
        )

        # Add combined plot to the timeline
        timeline.add(grid, f"Step {i}")
    timeline.add_schema(play_interval=30, is_auto_play=True)  # Adjust speed

    timeline.render("line3d_animated_path.html")


def matplot_randomwalk():
    """Create animated GIF of the 3D polymer path using matplotlib FuncAnimation."""
    filename = r'data_used_in_paper\calibration\path_coordinates_20250215_130504.txt'
    walk_data = np.array(read_path_from_txt(filename))  # Convert to NumPy array
    #walk_data = walk_data[0:100]
    num_steps = walk_data.shape[0]

    # Create figure and 3D axis
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    # Create a common normalization instance
    norm = plt.Normalize(0, num_steps)

    # Create an empty line collection and scatter plot with shared norm
    segments = [[walk_data[i], walk_data[i + 1]] for i in range(num_steps - 1)]
    line_collection = Line3DCollection([], cmap=cm.viridis, norm=norm)
    sc = ax.scatter([], [], [], c=[], cmap=cm.viridis, norm=norm, s=10)
    ax.add_collection(line_collection)

    # Set axis limits based on data
    ax.set_xlim(np.min(walk_data[:, 0])-2, np.max(walk_data[:, 0])+2)
    ax.set_ylim(np.min(walk_data[:, 1])-2, np.max(walk_data[:, 1])+2)
    ax.set_zlim(np.min(walk_data[:, 2])-2, np.max(walk_data[:, 2])+2)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Function to update the animation with slow rotation and color change
    def update_line(num, walk, line_collection, sc, ax):
        if num > 1:
            line_collection.set_segments(segments[:num - 1])
            # Colors range from 0 to num_steps for segments
            colors = np.linspace(0, num_steps, num - 1)
            line_collection.set_array(colors)

        # Update scatter points with matching color range
        if num > 0:
            sc._offsets3d = (walk[:num, 0], walk[:num, 1], walk[:num, 2])
            # Colors range from 0 to num_steps for points
            sc.set_array(np.linspace(0, num_steps, num))

        ax.view_init(elev=20, azim=num * 0.2 % 360)  # Slow rotation
        return line_collection, sc

    # Create animation
    ani = animation.FuncAnimation(fig, update_line, num_steps, fargs=(walk_data, line_collection, sc, ax), interval=1000)
    ani.save("random_walk.gif", writer="pillow", fps=20)
    plt.show()

#matplot_randomwalk()




#contact_matrix_func()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PAPER FIGURES — REGENERATE ALL PLOTS FROM SAVED DATA                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def regenerate_all_paper_plots():
    """Regenerate all figures from the paper using data in data_used_in_paper/.

    Plots produced
    --------------
    1-3. Fractal dimension (box counting, contact probability, gyration radius)
         for W = 0.00, 0.45, 4.20 — saved into each W folder
    4.   Spectral dimension d_s  (eigenvalue density of states)
    5.   Chemical dimension d_min (BFS topological vs Euclidean distance)
    6.   MSD from Rouse eigenvalue spectrum — with translational motion
    7.   MSD from Rouse eigenvalue spectrum — without translational motion
    8.   Langevin dynamics MSD — clean version
    9.   Langevin dynamics MSD — dirty version (regime-specific fits)
    """
    import matplotlib
    matplotlib.use('Agg')

    fig_dir = r'data_used_in_paper\paper_figures'
    os.makedirs(fig_dir, exist_ok=True)

    def _save_open_figs(prefix):
        figs = plt.get_fignums()
        for i, num in enumerate(figs):
            fig = plt.figure(num)
            suffix = f"_{i+1}" if len(figs) > 1 else ""
            path = os.path.join(fig_dir, f"{prefix}{suffix}.png")
            fig.savefig(path, dpi=300, bbox_inches='tight')
            print(f"  Saved: {path}")
        plt.close('all')

    print("=" * 60)
    print("  REGENERATING ALL PAPER FIGURES")
    print(f"  Standalone plots saved to: {os.path.abspath(fig_dir)}")
    print("=" * 60)

    # ── 1-3. Fractal dimension for each W value ─────────────────────────────
    import shutil

    def _copy_df_plots_to_figures(w_folder, w_val, plot_names=None):
        if plot_names is None:
            plot_names = ['box_counting', 'contact_probability', 'gyration_radius']
        for plot_name in plot_names:
            src = os.path.join(w_folder, f'{plot_name}.png')
            dst = os.path.join(fig_dir, f'{plot_name}_w_{w_val}.png')
            if os.path.exists(src):
                shutil.copy2(src, dst)
                print(f"  Saved: {dst}")

    print("\n[1/9] Fractal dimension — W = 0.00 (SAW)")
    analyze_paths_folder(r'data_used_in_paper\W_0.00\paths', W=0.0)
    _copy_df_plots_to_figures(r'data_used_in_paper\W_0.00', '0.0', ['gyration_radius'])
    plt.close('all')

    print("\n[2/9] Fractal dimension — W = 0.45")
    analyze_paths_folder(r'data_used_in_paper\W_0.45\paths', W=0.45)
    _copy_df_plots_to_figures(r'data_used_in_paper\W_0.45', '0.45', ['gyration_radius'])
    plt.close('all')

    print("\n[3/9] Fractal dimension — W = 4.20 (collapsed)")
    analyze_paths_folder(r'data_used_in_paper\W_4.20\paths', W=4.2)
    _copy_df_plots_to_figures(r'data_used_in_paper\W_4.20', '4.2')
    plt.close('all')

    # ── 4. Spectral dimension d_s ────────────────────────────────────────────
    print("\n[4/9] Spectral dimension d_s")
    eigenlist_ds = import_eigenvalues(
        r"data_used_in_paper\msd_eigenvalues\averaged_msd_frequencies_20250602_161154.txt")
    eigenlist_ds = np.array(eigenlist_ds) ** 2
    manual_spectal_dim(eigenlist_ds, [], 1, 0.5)
    _save_open_figs("spectral_dimension_ds")

    # ── 5. Chemical dimension d_min ──────────────────────────────────────────
    print("\n[5/9] Chemical dimension d_min")
    dstester()
    _save_open_figs("chemical_dimension_dmin")

    # ── 6-7. MSD from Rouse eigenvalue spectrum ────────────────────────────
    print("\n[6/9] MSD from eigenvalue spectrum — with translational motion (trans=0)")
    time_msd_solo(trans=0)
    _save_open_figs("msd_eigenvalue_with_trans")

    print("\n[7/9] MSD from eigenvalue spectrum — without translational motion (trans=1)")
    time_msd_solo(trans=1)
    _save_open_figs("msd_eigenvalue_no_trans")

    # ── 8-9. Langevin dynamics MSD plots ─────────────────────────────────────
    print("\n[8/9] Langevin dynamics MSD — clean")
    read_msd_and_plot_all()
    _save_open_figs("ld_msd_clean")

    print("\n[9/9] Langevin dynamics MSD — dirty (regime fits)")
    read_msd_and_plot_all_dirty()
    _save_open_figs("ld_msd_dirty")

    print("\n" + "=" * 60)
    print("  ALL PAPER FIGURES GENERATED")
    print("=" * 60)


# ══════════════════════════════════════════════════════════════════════════
# Entry points — uncomment ONE of the lines below to run
# ══════════════════════════════════════════════════════════════════════════

def run_simulation(length=10000, W=4.2, samples=30, spectral=True):
    """Run the full SAW simulation pipeline.

    Parameters
    ----------
    length : int
        Chain length in monomers (paper uses 5000 for W=0/0.45, 10000 for W=4.2).
        If you try to get equilibrium, make sure you turn on MC sampling
    W : float
        Boltzmann attraction parameter (0 = SAW, 0.45 = theta-like, 4.2 = collapsed).
    samples : int
        Number of independent configurations to generate (paper uses 100).
    spectral : bool
        If True, compute spectral dimension d_s, chemical distance d_min,
        and MSD from the Kirchhoff eigenvalue spectrum per sample.
    """
    global USE_SPECTRAL
    USE_SPECTRAL = spectral
    import matplotlib
    matplotlib.use('Agg')
    print(f"=== SIMULATION: N={length}, W={W}, samples={samples}, spectral={spectral} ===")
    radiusavg(SAWR, length, W, samples=samples)

if __name__ == '__main__':
    regenerate_all_paper_plots()
    run_simulation(length=10000, W=4.2, samples=30, spectral=True)