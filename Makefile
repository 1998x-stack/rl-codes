# ──────────────────────────────────────────────────────
# RL Codes — Makefile
# ──────────────────────────────────────────────────────

.PHONY: help train verify clean docker-build docker-run install test

# Default: show help
help:
	@echo "RL Codes — Reinforcement Learning Algorithms"
	@echo ""
	@echo "Usage:"
	@echo "  make train ALGO=dqn ENV=CartPole-v1  Train an algorithm"
	@echo "  make verify                            Test all 23 algorithms"
	@echo "  make clean                             Remove models/logs"
	@echo "  make docker-build                      Build Docker images"
	@echo "  make docker-run                        Run in Docker"
	@echo "  make install                           Install dependencies"
	@echo "  make test                              Run pytest"
	@echo ""
	@echo "Algorithms: dqn, double_dqn, dueling_dqn, c51, rainbow, naf,"
	@echo "  reinforce, reinforce_baseline, reinforce_continuous,"
	@echo "  reparam_pg, acktr, a2c, a3c, discrete_ppo, discrete_sac,"
	@echo "  ppo, sac, sac_v1, ddpg, td3, tqc, gail, her"

# Train (override ALGO and ENV)
ALGO ?= dqn
ENV ?= CartPole-v1
EPISODES ?= 100
train:
	python train.py --algo $(ALGO) --env $(ENV) --episodes $(EPISODES)

# Verify all 23 algorithms
verify:
	@python -c "\
	import warnings; warnings.filterwarnings('ignore')\n\
	from rl_core.factory import AgentFactory\n\
	import gymnasium as gym, numpy as np\n\
	f = AgentFactory()\n\
	tests = [\n\
	    ('dqn','CartPole-v1','off'),('double_dqn','CartPole-v1','off'),('dueling_dqn','CartPole-v1','off'),\n\
	    ('c51','CartPole-v1','off'),('rainbow','CartPole-v1','off'),('naf','Pendulum-v1','off'),\n\
	    ('reinforce','CartPole-v1','on'),('reinforce_baseline','CartPole-v1','on'),\n\
	    ('reinforce_continuous','Pendulum-v1','on'),('reparam_pg','Pendulum-v1','on'),('acktr','CartPole-v1','on'),\n\
	    ('a2c','CartPole-v1','on'),('a3c','CartPole-v1','on'),('discrete_ppo','CartPole-v1','on'),\n\
	    ('discrete_sac','CartPole-v1','off'),('ppo','Pendulum-v1','on'),('sac','Pendulum-v1','off'),\n\
	    ('sac_v1','Pendulum-v1','off'),('ddpg','Pendulum-v1','off'),('td3','Pendulum-v1','off'),\n\
	    ('tqc','Pendulum-v1','off'),('gail','Pendulum-v1','off'),('her','Pendulum-v1','off'),\n\
	]\n\
	ok=fail=0\n\
	for name,env_name,mode in tests:\n\
	    try:\n\
	        a = f.create(name, env_name); e = gym.make(env_name); s,_ = e.reset()\n\
	        for _ in range(30):\n\
	            act = a.act(s); ns,r,t,tr,_ = e.step(act if isinstance(act, np.ndarray) else act)\n\
	            if mode=='off': a.store(s,act,r,ns,t or tr); a.update()\n\
	            else: a.record_reward(s,act,r,t or tr)\n\
	            s = ns\n\
	            if t or tr: break\n\
	        if mode=='on': a.update()\n\
	        e.close(); print(f'✅ {name}'); ok += 1\n\
	    except Exception as ex: print(f'❌ {name}: {ex}'); fail += 1\n\
	print(f'\n=== {ok}/23 OK, {fail} FAILED ===')\n\
	"

# Clean generated files
clean:
	rm -rf models/ logs/ tensorboard_logs/ __pycache__/ */__pycache__/
	find . -name "*.pth" -delete
	find . -name "*.pt" -delete

# Docker
docker-build:
	docker build -t rl-codes:cpu --target cpu .
	docker build -t rl-codes:gpu --target gpu .

docker-run:
	docker compose up rl-cpu

# Install
install:
	pip install -r requirements.txt

# Test
test:
	python -m pytest tests/ -v
