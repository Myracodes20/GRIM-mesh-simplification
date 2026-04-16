"""
custom_qem_fixed.py - Robust QEM simplifier with proper vertex removal and collapse recording.
"""

import numpy as np
import heapq
from collections import defaultdict

class CustomQEMSimplifier:
    def __init__(self, vertices, faces, importance_func=None):
        """
        vertices: (N,3) array
        faces: (M,3) array
        importance_func: callable(edge_key) -> float (higher = more important, preserved longer)
        """
        self.vertices = np.array(vertices, dtype=np.float64)
        self.faces = np.array(faces, dtype=np.int32)
        self.importance_func = importance_func
        self.collapse_sequence = []
        
        self.N = len(self.vertices)
        
        # 1. State Tracking (avoids rebuilding arrays)
        self.valid_vertices = np.ones(self.N, dtype=bool)
        self.valid_faces = np.ones(len(self.faces), dtype=bool)
        
        # 2. Build Adjacency List (Vertex -> Faces)
        self.vf = [set() for _ in range(self.N)]
        for fi, f in enumerate(self.faces):
            for v in f:
                self.vf[v].add(fi)
                
        # 3. Precompute initial Face Normals
        self.face_normals = np.zeros((len(self.faces), 3))
        for fi in range(len(self.faces)):
            self._update_face_normal(fi)
            
        # 4. Precompute Vertex Quadrics (Weighted by Area)
        self.quadrics = np.zeros((self.N, 4, 4))
        for fi, f in enumerate(self.faces):
            Qf = self.compute_face_quadric(fi)
            for v in f:
                self.quadrics[v] += Qf

        # --- NEW: Apply boundary preservation walls ---
        self._apply_boundary_penalties(weight=1000.0)
                
        # 5. Heap and Versioning
        # version array tracks vertex modifications to lazily invalidate old heap entries
        self.versions = np.zeros(self.N, dtype=np.int32)
        self.heap = []

    def _update_face_normal(self, fi):
        v0, v1, v2 = self.faces[fi]
        p0, p1, p2 = self.vertices[v0], self.vertices[v1], self.vertices[v2]
        cross = np.cross(p1-p0, p2-p0)
        norm = np.linalg.norm(cross)
        if norm > 1e-10:
            self.face_normals[fi] = cross / norm
        else:
            self.face_normals[fi] = np.zeros(3)

    def compute_face_quadric(self, fi):
        v0, v1, v2 = self.faces[fi]
        p0, p1, p2 = self.vertices[v0], self.vertices[v1], self.vertices[v2]
        cross = np.cross(p1-p0, p2-p0)
        norm = np.linalg.norm(cross)
        if norm < 1e-10:
            return np.zeros((4,4))
        
        normal = cross / norm
        area = norm * 0.5  # Critical fix: weight by face area
        
        a, b, c = normal
        d = -np.dot(normal, p0)
        
        K = np.array([
            [a*a, a*b, a*c, a*d],
            [a*b, b*b, b*c, b*d],
            [a*c, b*c, c*c, c*d],
            [a*d, b*d, c*d, d*d]
        ])
        return K * area 

    def edge_cost_and_point(self, v0, v1):
        Q = self.quadrics[v0] + self.quadrics[v1]
        A = Q[:3,:3]
        b = -Q[:3,3]
        
        candidates = [
            self.vertices[v0],
            self.vertices[v1],
            (self.vertices[v0] + self.vertices[v1]) / 2.0
        ]
        
        # FIX 1: Safely check determinant instead of forcing inversion
        det = np.linalg.det(A)
        if abs(det) > 1e-6:
            try:
                p_opt = np.linalg.solve(A, b)
                
                # FIX 2: Sanity Check (Distance Clamp)
                # Ensure the optimal point hasn't "shot off" into space due to 
                # numerical instability on nearly-flat surfaces.
                edge_vec = self.vertices[v1] - self.vertices[v0]
                edge_len = np.linalg.norm(edge_vec)
                dist = np.linalg.norm(p_opt - self.vertices[v0])
                
                # Only accept p_opt if it stays relatively close to the original edge
                if dist <= max(edge_len * 2.0, 1e-5):
                    candidates.append(p_opt)
            except np.linalg.LinAlgError:
                pass
            
        best_cost = float('inf')
        best_point = None
        for p in candidates:
            p4 = np.append(p, 1.0)
            cost = p4 @ Q @ p4
            if cost < best_cost:
                best_cost = cost
                best_point = p
                
        return best_cost, best_point

    def get_hybrid_cost(self, v0, v1, qem_cost):
        if self.importance_func is None:
            return qem_cost
        key = (min(v0,v1), max(v0,v1))
        imp = self.importance_func(key)
        return qem_cost * (1.0 + imp)

    def _add_edge_to_heap(self, v0, v1):
        if not self.valid_vertices[v0] or not self.valid_vertices[v1]:
            return
        qem_cost, point = self.edge_cost_and_point(v0, v1)
        hybrid_cost = self.get_hybrid_cost(v0, v1, qem_cost)
        
        # Store versions to ignore stale heap data later
        heapq.heappush(self.heap, (hybrid_cost, self.versions[v0], self.versions[v1], v0, v1, point))

    def _init_heap(self):
        edges = set()
        for f in self.faces:
            for i in range(3):
                v0, v1 = f[i], f[(i+1)%3]
                edges.add((min(v0,v1), max(v0,v1)))
                
        for v0, v1 in edges:
            self._add_edge_to_heap(v0, v1)

    def _check_normal_flip(self, v0, v1, new_point):
        """Simulates collapse and checks if any neighbor face normals flip."""
        shared_faces = self.vf[v0].intersection(self.vf[v1])
        
        for v in (v0, v1):
            for fi in self.vf[v]:
                if fi in shared_faces: 
                    continue 
                
                if not self.valid_faces[fi]: 
                    continue
                    
                f = self.faces[fi]
                pts = [new_point if fv == v0 or fv == v1 else self.vertices[fv] for fv in f]
                
                cross = np.cross(pts[1]-pts[0], pts[2]-pts[0])
                norm = np.linalg.norm(cross)
                if norm < 1e-10:
                    return True 
                    
                new_normal = cross / norm
                
                # FIX 3: Stricter fold-over penalty
                # Changed from -0.1 to 0.2. This ensures faces don't shear or fold 
                # too aggressively, preserving sharp corners better.
                if np.dot(self.face_normals[fi], new_normal) < 0.2:
                    return True
        return False
    
    def _apply_boundary_penalties(self, weight=1000.0):
        """Finds open boundary edges and adds heavy perpendicular quadrics to preserve them."""
        # 1. Map edges to the faces that share them
        edge_faces = defaultdict(list)
        for fi, valid in enumerate(self.valid_faces):
            if not valid: continue
            f = self.faces[fi]
            for i in range(3):
                v0, v1 = f[i], f[(i+1)%3]
                edge_key = (min(v0, v1), max(v0, v1))
                edge_faces[edge_key].append(fi)

        # 2. Process edges that belong to exactly ONE face (boundaries)
        for (v0, v1), f_indices in edge_faces.items():
            if len(f_indices) == 1:
                fi = f_indices[0]
                face_normal = self.face_normals[fi]
                
                p0, p1 = self.vertices[v0], self.vertices[v1]
                edge_vec = p1 - p0
                edge_len = np.linalg.norm(edge_vec)
                
                if edge_len < 1e-10:
                    continue
                    
                # Create a plane perpendicular to the face, passing through the edge
                # Cross product of the edge and the face normal
                boundary_normal = np.cross(edge_vec, face_normal)
                bn_norm = np.linalg.norm(boundary_normal)
                
                if bn_norm < 1e-10:
                    continue
                    
                boundary_normal /= bn_norm
                
                # Calculate Quadric for this penalty plane
                a, b, c = boundary_normal
                d = -np.dot(boundary_normal, p0)
                
                K = np.array([
                    [a*a, a*b, a*c, a*d],
                    [a*b, b*b, b*c, b*d],
                    [a*c, b*c, c*c, c*d],
                    [a*d, b*d, c*d, d*d]
                ])
                
                # Weight it by edge length and the heavy penalty factor
                penalty_Q = K * (edge_len * weight)
                
                # Add this protective wall to the initial vertex quadrics
                self.quadrics[v0] += penalty_Q
                self.quadrics[v1] += penalty_Q

    def simplify(self, target_faces, verbose=True):
        self._init_heap()
        current_faces = np.sum(self.valid_faces)
        iteration = 0
        
        while current_faces > target_faces and self.heap:
            cost, ver0, ver1, v0, v1, new_point = heapq.heappop(self.heap)
            
            # Reject if stale or already collapsed
            if not self.valid_vertices[v0] or not self.valid_vertices[v1]: continue
            if ver0 != self.versions[v0] or ver1 != self.versions[v1]: continue
            
            # Reject if it folds the mesh inside out
            if self._check_normal_flip(v0, v1, new_point):
                continue
                
            # --- PERFORM COLLAPSE (Merge v1 into v0) ---
            self.collapse_sequence.append((v0, v1))
            
            # 1. Update v0 geometric and quadric data
            self.quadrics[v0] += self.quadrics[v1]
            self.vertices[v0] = new_point
            self.versions[v0] += 1
            
            # 2. Kill v1
            self.valid_vertices[v1] = False
            self.versions[v1] += 1
            
            # 3. Migrate v1's faces to v0
            faces_to_update = list(self.vf[v1])
            for fi in faces_to_update:
                if not self.valid_faces[fi]: continue
                
                f = self.faces[fi]
                new_f = [v0 if v == v1 else v for v in f]
                self.faces[fi] = np.array(new_f, dtype=np.int32)
                
                self.vf[v1].remove(fi)
                self.vf[v0].add(fi)
                
                # If face degenerates (v0 appears twice), delete it
                if len(set(new_f)) < 3:
                    self.valid_faces[fi] = False
                    current_faces -= 1
                    for v in set(new_f):
                        if fi in self.vf[v]:
                            self.vf[v].remove(fi)
                else:
                    self._update_face_normal(fi)
                    
            # 4. Re-evaluate edges for v0
            neighbors = set()
            for fi in self.vf[v0]:
                for v in self.faces[fi]:
                    if v != v0 and self.valid_vertices[v]:
                        neighbors.add(v)
                        
            for neighbor in neighbors:
                self._add_edge_to_heap(min(v0, neighbor), max(v0, neighbor))
                
            iteration += 1
            if verbose and iteration % 500 == 0:
                print(f"  Iter {iteration}: faces = {current_faces}")
                
        if verbose:
            print(f"Simplification done. Final faces: {current_faces}")
            
        return self._build_final_mesh()
    def _build_final_mesh(self):
        """Cleans up the valid flags and returns a tight array of vertices and faces."""
        new_idx = 0
        idx_map = {}
        final_vertices = []
        
        for i, valid in enumerate(self.valid_vertices):
            if valid:
                idx_map[i] = new_idx
                final_vertices.append(self.vertices[i])
                new_idx += 1
        
        final_faces = []
        skipped = 0
        for i, valid in enumerate(self.valid_faces):
            if not valid:
                continue
            f = self.faces[i]
            try:
                new_f = [idx_map[f[0]], idx_map[f[1]], idx_map[f[2]]]
                final_faces.append(new_f)
            except KeyError as e:
                # Face references a vertex that was invalidated – skip this face
                skipped += 1
                continue
        
        if skipped > 0:
            print(f"Warning: Skipped {skipped} faces with missing vertices")
        
        return np.array(final_vertices), np.array(final_faces), self.collapse_sequence
    @staticmethod
    def compute_importance_from_collapse_sequence(vertices, faces, collapse_sequence):
        """
        Assigns importance scores to edges based on collapse order.
        Later collapses = higher importance. Uncollapsed (survivors) = 1.0.
        """
        n_edges = len(collapse_sequence)
        importance = {}
        for order, (v0, v1) in enumerate(collapse_sequence):
            # Normalize order to [0,1], later = higher importance
            imp = order / max(1, n_edges - 1)
            importance[(min(v0,v1), max(v0,v1))] = imp
            
        # Map edge importance to vertex importance (average of incident edges)
        vertex_imp = np.zeros(len(vertices))
        edge_count = np.zeros(len(vertices))
        for (v0,v1), imp in importance.items():
            vertex_imp[v0] += imp
            vertex_imp[v1] += imp
            edge_count[v0] += 1
            edge_count[v1] += 1
            
        # Average importance for vertices that WERE collapsed
        collapsed_mask = edge_count > 0
        vertex_imp[collapsed_mask] /= edge_count[collapsed_mask]
        
        # THE SURVIVOR FIX: Vertices that were never collapsed are the most important
        vertex_imp[~collapsed_mask] = 1.0 
        
        return vertex_imp, importance


def test_custom_qem():
    import trimesh
    from pathlib import Path
    
    # Use a generic fallback if the user's path is broken
    test_file = Path("data\\raw_obj\\ModelNet40\\bookshelf\\train\\bookshelf_0001.obj")
    if not test_file.exists():
        print("Test file not found. Generating a sphere for testing instead.")
        mesh = trimesh.creation.icosphere(subdivisions=3)
    else:
        mesh = trimesh.load(test_file, force='mesh')
        
    print(f"Original: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
    
    simplifier = CustomQEMSimplifier(mesh.vertices, mesh.faces)
    
    # Try collapsing to half its size
    target = max(10, len(mesh.faces) // 2)
    verts, faces, seq = simplifier.simplify(target_faces=target, verbose=True)
    print(f"Collapse sequence length: {len(seq)}")
    
    out_mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    out_mesh.export("test_custom.obj")
    print("Saved test_custom.obj")

if __name__ == "__main__":
    test_custom_qem()