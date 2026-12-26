using TDMPC2, LinearAlgebra, JSON3, ZipArchives
BLAS.set_num_threads(1)
root = joinpath(@__DIR__,"..")
archive = ZipReader(read(joinpath(root,"runs","reference.zip")))
cases = JSON3.read(zip_readentry(archive,"cases.json"))
models = Dict(string(k)=>load_model(k) for k in (:mt30,:mt80))
err(a,b) = maximum(abs.(vec(a).-b))

function compare(x)
    m = haskey(models,x.model) ? models[x.model] : load_model(Symbol(x.model))
    t = ControlTask(x.task)
    z = encode(m,t,x.observation)
    a = prior(m,t,z)
    q = [only(v) for v in qvalues(m,t,z,a)]
    result = (;model=x.model,task=x.task,latent=err(z,x.latent),prior=err(a,x.prior),
              dynamics=err(transition(m,t,z,a),x.next),q=err(q,x.q),
              reward=abs(only(predict_reward(m,t,z,a))-x.reward))
    if haskey(x,:plan)
        p,c = Planner(t),PlanConfig()
        p.previous[:] .= x.plan.initial
        d = t.act
        function draw(key,shape...)
            b = zip_readentry(archive,"$(x.model)/$(x.task)/$key")
            reshape(reinterpret(Float32,b),shape...)
        end
        noise = (;policy=draw("policy",d,c.policy,c.horizon),
                 candidates=draw("candidates",d,c.samples-c.policy,c.horizon,c.iterations),
                 terminal=draw("terminal",d,c.samples,c.iterations),
                 gumbel=draw("gumbel",c.elites))
        trace = NamedTuple[]
        act = plan!(p,m,x.observation;noise,trace)
        ranks = [count(row.indices .!= ref) for (row,ref) in zip(trace,x.plan.indices)]
        changes = [length(setdiff(row.indices,ref)) for (row,ref) in zip(trace,x.plan.indices)]
        value = [err(row.values,ref) for (row,ref) in zip(trace,x.plan.values)]
        result = (;result...,action=err(act,x.plan.action),mean=err(p.previous,x.plan.mean),
                  ranks,changes,value)
    end
    result
end
rows = map(compare,cases)
@assert length(rows) in (24,36)
@assert count(x->haskey(x,:action),rows)==6
write(joinpath(root,"runs","comparison.json"),JSON3.write(rows))
for (key,limit) in pairs((latent=5e-6,prior=5e-4,dynamics=1e-5,reward=2e-5,
                          q=1e-3,mean=3e-3,action=2e-2))
    peak = maximum(get(r,key,0.) for r in rows)
    println(key," ",peak)
    @assert peak<limit
end
