using Pluto
session=Pluto.ServerSession(options=Pluto.Configuration.from_flat_kwargs(disable_writing_notebook_files=true))
notebook=Pluto.SessionActions.open(session,normpath(joinpath(@__DIR__,"..","parallel_ankle.jl"));run_async=false)
errors=[(c.cell_id,c.output.body) for c in notebook.cells if c.errored]
println("PLUTO_ERRORS ",errors)
@assert isempty(errors)
initial=Pluto.WorkspaceManager.eval_fetch_in_workspace((session,notebook),:(copy(q)))
notebook.bonds[:pitch_deg]=Pluto.BondValue(-20.0)
notebook.bonds[:roll_deg]=Pluto.BondValue(8.0)
Pluto.set_bond_values_reactive(session=session,notebook=notebook,bound_sym_names=[:pitch_deg,:roll_deg],run_async=false)
errors=[(c.cell_id,c.output.body) for c in notebook.cells if c.errored]
@assert isempty(errors) errors
updated=Pluto.WorkspaceManager.eval_fetch_in_workspace((session,notebook),:(copy(q)))
@assert updated ≈ deg2rad.([-20.0,8.0])
@assert initial != updated
if !isempty(ARGS)
    write(ARGS[1],Pluto.generate_html(notebook))
end
println("PLUTO_REACTIVE_PASS ",initial," -> ",updated)
Pluto.SessionActions.shutdown(session,notebook)
