#!/usr/bin/env python3
"""Optimización topológica de una silla con JAX-FEM (2D, SIMP + MMA).

Dominio 0,90×0,90 m con silueta de silla: asiento y respaldo pasivos
sólidos, vacío pasivo sobre el asiento y tras el respaldo, y región de
diseño bajo el asiento donde las patas deben crecer. Cargas: 750 N sobre
el asiento y 150 N horizontales sobre el respaldo; apoyos en la base.
Espesor supuesto 0,45 m para volúmenes en dm³. Guarda datos_silla.npz
con densidades por iteración, cumplimiento y volúmenes medidos.

Uso en Magi: ~/conda-envs/jax-fem/bin/python silla_jaxfem.py
"""
import os
import sys

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, "/home/rixuko/jax-fem")

import numpy as onp
import jax
import jax.numpy as jnp

from jax_fem.generate_mesh import Mesh, rectangle_mesh
from jax_fem.mma import optimize
from jax_fem.problem import Problem
from jax_fem.solver import ad_wrapper

LX = LY = 0.90
NX = NY = 60
ESPESOR = 0.45
E_MAX, E_MIN, NU, PENAL = 2.4e9, 2.4e3, 0.3, 3.0
FRACCION = 0.35
ITERACIONES = 60
# Tracciones (Pa): fuerza total / (longitud cargada · espesor).
TRACCION_ASIENTO = -750.0 / (0.54 * ESPESOR)
TRACCION_RESPALDO = 150.0 / (0.24 * ESPESOR)


def es_solido_pasivo(cx, cy):
    """True si el centro de celda es asiento o respaldo pasivo sólido."""
    asiento = (cy >= 0.42) & (cy <= 0.48) & (cx <= 0.60)
    respaldo = (cx >= 0.54) & (cx <= 0.60) & (cy >= 0.42)
    return asiento | respaldo


def es_vacio_pasivo(cx, cy):
    """True si el centro de celda es vacío pasivo (fuera de la silueta)."""
    sobre_asiento = (cy > 0.48) & (cx < 0.54)
    tras_respaldo = cx > 0.60
    return sobre_asiento | tras_respaldo


def apoyo(punto):
    """True en los apoyos de la base (frente y fondo de la silla)."""
    return jnp.logical_and(
        jnp.isclose(punto[1], 0.0, atol=1e-5),
        jnp.logical_or(punto[0] <= 0.12 + 1e-5, punto[0] >= 0.48 - 1e-5))


def carga_asiento(punto):
    """True en la cara superior del asiento (y=0,48, x≤0,54)."""
    return jnp.logical_and(jnp.isclose(punto[1], 0.48, atol=1e-5), punto[0] <= 0.54 + 1e-5)


def carga_respaldo(punto):
    """True en la cara frontal del respaldo (x=0,54, y entre 0,66 y 0,90)."""
    return jnp.logical_and(jnp.isclose(punto[0], 0.54, atol=1e-5), punto[1] >= 0.66 - 1e-5)


def cero(punto):
    """Valor de Dirichlet nulo en los apoyos."""
    del punto
    return 0.0


class SillaTopOpt(Problem):
    """Elasticidad lineal 2D con módulo SIMP según densidad."""

    def custom_init(self):
        """Marca todas las celdas como variables de diseño para MMA."""
        self.fe = self.fes[0]
        self.fe.flex_inds = onp.arange(self.fe.num_cells)

    def get_tensor_map(self):
        """Ley constitutiva con E = Emin + (Emax−Emin)·θ³."""
        def stress(u_grad, theta):
            """Tensión a partir del gradiente de desplazamiento y θ."""
            e_mod = E_MIN + (E_MAX - E_MIN) * theta[0] ** PENAL
            mu = e_mod / (2.0 * (1.0 + NU))
            lmbda = e_mod * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
            epsilon = 0.5 * (u_grad + u_grad.T)
            return lmbda * jnp.trace(epsilon) * jnp.eye(self.dim) + 2.0 * mu * epsilon
        return stress

    def get_surface_maps(self):
        """Mapas de superficie: menos la tracción (convención jax-fem)."""
        def mapa_asiento(u, x):
            """Tracción vertical del asiento con signo de residuo."""
            del u, x
            return jnp.array([0.0, -TRACCION_ASIENTO])

        def mapa_respaldo(u, x):
            """Tracción horizontal del respaldo con signo de residuo."""
            del u, x
            return jnp.array([-TRACCION_RESPALDO, 0.0])
        return [mapa_asiento, mapa_respaldo]

    def set_params(self, params):
        """Conecta la densidad por celda con las variables internas."""
        self.full_params = params
        thetas = jnp.repeat(params[:, None, :], self.fe.num_quads, axis=1)
        self.internal_vars = [thetas]

    def compute_compliance(self, sol):
        """Cumplimiento ∫t·u dS sumando asiento y respaldo (julios)."""
        fe = self.fes[0]
        tracciones = [jnp.array([0.0, TRACCION_ASIENTO]),
                      jnp.array([TRACCION_RESPALDO, 0.0])]
        total = 0.0
        for s in range(2):
            boundary_inds = self.boundary_inds_list[s]
            sol_caras = sol[fe.cells][boundary_inds[:, 0]]
            u_cara = jnp.sum(sol_caras[:, None, :, :]
                             * self.selected_face_shape_vals[s][:, :, :, None], axis=2)
            nanson = self.nanson_scale[s][:, 0, :]
            total = total + jnp.sum(tracciones[s] * u_cara * nanson[:, :, None])
        return total * ESPESOR


def main():
    """Ejecuta la optimización y guarda datos_silla.npz junto al script."""
    meshio_mesh = rectangle_mesh(NX, NY, LX, LY)
    jax_mesh = Mesh(meshio_mesh.points, meshio_mesh.cells_dict["quad"])
    problema = SillaTopOpt(
        jax_mesh, vec=2, dim=2, ele_type="QUAD4",
        dirichlet_bc_info=[[apoyo, apoyo], [0, 1], [cero, cero]],
        location_fns=[carga_asiento, carga_respaldo])
    fe = problema.fes[0]
    fe.points = onp.asarray(fe.points)
    fe.cells = onp.asarray(fe.cells)
    fe.JxW = onp.asarray(fe.JxW)
    centros = fe.points[fe.cells].mean(axis=1)
    solido = es_solido_pasivo(centros[:, 0], centros[:, 1])
    vacio = es_vacio_pasivo(centros[:, 0], centros[:, 1])
    diseno = ~(solido | vacio)
    print(f"Malla {NX}x{NY}={fe.num_cells} celdas, {fe.num_total_dofs} dof; "
          f"diseño {diseno.sum()}, sólido {solido.sum()}, vacío {vacio.sum()}", flush=True)
    print(f"Caras asiento {len(problema.boundary_inds_list[0])}, "
          f"respaldo {len(problema.boundary_inds_list[1])}", flush=True)

    fwd = ad_wrapper(problema, solver_options={"petsc_solver": {"ksp_type": "preonly", "pc_type": "lu",
                                                     "factor_solver_type": "mumps"}},
                     adjoint_solver_options={"petsc_solver": {"ksp_type": "preonly", "pc_type": "lu",
                                                               "factor_solver_type": "mumps"}})

    def fisica(rho):
        """Densidad física: pasivas fijas, diseño según MMA."""
        return onp.where(solido[:, None], 1.0,
                         onp.where(vacio[:, None], 0.001, rho))

    densidades, cumplimientos = [], []

    def j_total(params):
        """Cumplimiento y solución para una densidad física."""
        sol = fwd(params)[0]
        return problema.compute_compliance(sol), sol

    def objetivo(rho):
        """Objetivo MMA: cumplimiento y gradiente (0 en pasivas)."""
        rho_fis = fisica(onp.asarray(rho))
        (valor, sol), grad = jax.value_and_grad(j_total, has_aux=True)(jnp.asarray(rho_fis))
        densidades.append(rho_fis[:, 0].reshape(NX, NY).T.copy())
        cumplimientos.append(float(valor))
        print(f"[iter {len(cumplimientos)-1}] compliance={float(valor):.6e} "
              f"vol_diseno={rho_fis[diseno].mean():.4f}", flush=True)
        grad = onp.asarray(grad) * diseno[:, None]
        return valor, grad

    def restriccion(rho, epoch):
        """Restricción: fracción de volumen de la región de diseño."""
        del epoch
        rho_fis = fisica(onp.asarray(rho))
        valor = rho_fis[diseno].mean() / FRACCION - 1.0
        grad = onp.zeros_like(rho_fis)
        grad[diseno] = 1.0 / (diseno.sum() * FRACCION)
        return onp.array([valor]), grad[None, ...]

    rho_ini = onp.full((fe.num_cells, 1), FRACCION)
    rho_ini[solido] = 1.0
    rho_ini[vacio] = 0.001
    rho_opt = optimize(fe, rho_ini,
                       {"maxIters": ITERACIONES, "movelimit": 0.12,
                        "filter_type": "sensitivity"},
                       objetivo, restriccion, numConstraints=1)
    rho_final = fisica(onp.asarray(rho_opt))
    area_celda = (LX / NX) * (LY / NY)
    # Volumen inicial: bloque macizo de la silueta (diseño lleno + pasivo).
    vol_inicial = float((diseno.sum() + solido.sum()) * area_celda * ESPESOR * 1000)
    vol_final = float(rho_final.sum() * area_celda * ESPESOR * 1000)
    # Verificación: desplazamiento máximo en nodos del asiento.
    sol_final = fwd(jnp.asarray(rho_final))[0]
    nodos_asiento = onp.isclose(fe.points[:, 1], 0.48, atol=1e-5) & (fe.points[:, 0] <= 0.54)
    desp_mm = float(onp.max(onp.linalg.norm(onp.asarray(sol_final)[nodos_asiento], axis=1)) * 1000)
    salida = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos_silla.npz")
    onp.savez(salida, densidades=onp.array(densidades),
              cumplimiento=onp.array(cumplimientos),
              vol_inicial_dm3=vol_inicial, vol_final_dm3=vol_final,
              fraccion_objetivo=FRACCION, iteraciones=len(cumplimientos),
              elementos=fe.num_cells, desplazamiento_max_mm=desp_mm)
    print(f"Volumen {vol_inicial:.2f} -> {vol_final:.2f} dm3; "
          f"desplazamiento asiento {desp_mm:.3f} mm; guardado {salida}", flush=True)


if __name__ == "__main__":
    main()
