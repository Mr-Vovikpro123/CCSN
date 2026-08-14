There are currently two methods of obtaining the initial data for the simulation: sedov_taylor.py and lane_emden.py.

Sedov-Taylor script (blast wave test) must be used in pair with "source_term_sphere" function.
Conversely, Lane-Emden script, which calculates initial parameters of an actual star, must be used in pair with "source_term_star" function.

The solver implemented in this project is based on HLLC method with MUSCL-PLM reconstructor + Van-Leer limiter and MUSCL-Hancock predictor. The solution of the source term is found using RK2 method.

The result of the simulation is saved on the disc as a numpy archive. render_data.py allows one to convert the simulation result into the animation: <img width="1697" height="1267" alt="image" src="https://github.com/user-attachments/assets/0148eb69-6166-43c9-864a-373933ad5575" />
