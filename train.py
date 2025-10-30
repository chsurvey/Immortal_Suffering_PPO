import os
import glob
import time
from datetime import datetime
import torch
import numpy as np
import gymnasium as gym
from PPO import PPO # PPO 클래스가 import되었다고 가정
import ray

################################### Training ###################################
def setup_training():
    print("============================================================================================")

    ####### initialize environment hyperparameters ######
    # TODO: 스타디움 환경 ID로 교체하세요 (예: "StadiumPlatformer-v0")
    # 연속 행동 예시: "Pendulum-v1", 이산 예시: "CartPole-v1"
    env_name = "Pendulum-v1"
    has_continuous_action_space = None  # 자동 판별로 바뀜
    max_ep_len = 1000  # max timesteps in one episode
    max_training_timesteps = int(3e6)  # break training loop if timeteps > max_training_timesteps

    print_freq = max_ep_len * 10  # print avg reward in the interval (in num timesteps)
    log_freq = max_ep_len * 2  # log avg reward in the interval (in num timesteps)
    save_model_freq = int(1e5)  # save model frequency (in num timesteps)

    action_std = 0.6  # starting std for action distribution (Multivariate Normal)
    action_std_decay_rate = 0.05  # linearly decay action_std (action_std = action_std - action_std_decay_rate)
    min_action_std = 0.1  # minimum action_std (stop decay after action_std <= min_action_std)
    action_std_decay_freq = int(2.5e5)  # action_std decay frequency (in num timesteps)
    #####################################################

    ## Note : print/log frequencies should be >= max_ep_len

    ################ PPO hyperparameters ################
    update_timestep = max_ep_len * 4  # update policy every n timesteps
    K_epochs = 80  # update policy for K epochs in one PPO update
    eps_clip = 0.2  # clip parameter for PPO
    gamma = 0.99  # discount factor

    lr_actor = 0.0003  # learning rate for actor network
    lr_critic = 0.001  # learning rate for critic network

    random_seed = 0  # set random seed if required (0 = no random seed)
    #####################################################

    print("training environment name : " + env_name)

    # Gymnasium API: reset -> (obs, info), step -> (obs, reward, terminated, truncated, info)
    env = gym.make(env_name)

    # state space dimension
    # 관측공간이 Box가 아닐 수도 있으니, 가능한 한 일관성 있게 일차원 벡터로 처리
    if hasattr(env.observation_space, "shape") and env.observation_space.shape is not None:
        state_dim = int(np.prod(env.observation_space.shape))
    else:
        raise ValueError("Unsupported observation space; please adapt preprocessing.")

    # action space dimension
    from gymnasium import spaces
    if isinstance(env.action_space, spaces.Box):
        has_continuous_action_space = True
        action_dim = int(np.prod(env.action_space.shape))
    elif isinstance(env.action_space, spaces.Discrete):
        has_continuous_action_space = False
        action_dim = env.action_space.n
    else:
        raise ValueError(f"Unsupported action space type: {type(env.action_space)}")

    ###################### logging ######################
    #### log files for multiple runs are NOT overwritten
    log_dir = "PPO_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + '/' + env_name + '/'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    #### get number of log files in log directory
    run_num = 0
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)

    #### create new log file for each run
    log_f_name = log_dir + '/PPO_' + env_name + "_log_" + str(run_num) + ".csv"
    print("current logging run number for " + env_name + " : ", run_num)
    print("logging at : " + log_f_name)
    #####################################################

    ################### checkpointing ###################
    run_num_pretrained = 0
    #### change this to prevent overwriting weights in same env_name folder
    directory = "PPO_preTrained"
    if not os.path.exists(directory):
        os.makedirs(directory)

    directory = directory + '/' + env_name + '/'
    if not os.path.exists(directory):
        os.makedirs(directory)

    checkpoint_path = directory + "PPO_{}_{}_{}.pth".format(env_name, random_seed, run_num_pretrained)
    print("save checkpoint path : " + checkpoint_path)
    #####################################################

    ############# print all hyperparameters #############
    print("--------------------------------------------------------------------------------------------")
    print("max training timesteps : ", max_training_timesteps)
    print("max timesteps per episode : ", max_ep_len)
    print("model saving frequency : " + str(save_model_freq) + " timesteps")
    print("log frequency : " + str(log_freq) + " timesteps")
    print("printing average reward over episodes in last : " + str(print_freq) + " timesteps")
    print("--------------------------------------------------------------------------------------------")
    print("state space dimension : ", state_dim)
    print("action space dimension : ", action_dim)
    print("--------------------------------------------------------------------------------------------")

    if has_continuous_action_space:
        print("Initializing a continuous action space policy")
        print("--------------------------------------------------------------------------------------------")
        print("starting std of action distribution : ", action_std)
        print("decay rate of std of action distribution : ", action_std_decay_rate)
        print("minimum std of action distribution : ", min_action_std)
        print("decay frequency of std of action distribution : " + str(action_std_decay_freq) + " timesteps")
    else:
        print("Initializing a discrete action space policy")
        print("--------------------------------------------------------------------------------------------")

    print("PPO update frequency : " + str(update_timestep) + " timesteps")
    print("PPO K epochs : ", K_epochs)
    print("PPO epsilon clip : ", eps_clip)
    print("discount factor (gamma) : ", gamma)
    print("--------------------------------------------------------------------------------------------")
    print("optimizer learning rate actor : ", lr_actor)
    print("optimizer learning rate critic : ", lr_critic)

    if random_seed:
        print("--------------------------------------------------------------------------------------------")
        print("setting random seed to ", random_seed)
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        try:
            env.reset(seed=random_seed)
            if hasattr(env.action_space, "seed"):
                env.action_space.seed(random_seed)
        except Exception as e:
            print(f"[warn] seeding not fully applied: {e}")
    #####################################################
    print("============================================================================================")

    ################ training procedure ################

    # initialize a PPO agent
    ppo_agent = PPO(
        state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space, action_std
    )

    # ---------------- Config dictionary ----------------
    cfg = {
        "env_name": env_name,
        "has_continuous_action_space": has_continuous_action_space,
        "max_ep_len": max_ep_len,
        "max_training_timesteps": max_training_timesteps,
        "update_timestep": update_timestep,
        "K_epochs": K_epochs,
        "eps_clip": eps_clip,
        "gamma": gamma,
        "action_std_decay_freq": action_std_decay_freq,
        "action_std_decay_rate": action_std_decay_rate,
        "min_action_std": min_action_std,
        "log_freq": log_freq,
        "print_freq": print_freq,
        "save_model_freq": save_model_freq,
        "log_f_name": log_f_name,
        "checkpoint_path": checkpoint_path,
    }

    return env, ppo_agent, cfg

def collect_rollout(env_name, policy_params, cfg, seed=None):
    """환경을 새로 생성하고, 주어진 policy로 rollout 데이터를 수집한다."""
    import gymnasium as gym
    import numpy as np
    import torch

    # 1. 환경 생성
    env = gym.make(env_name)
    if seed is not None:
        env.reset(seed=seed)

    # 2. 정책 초기화 (PPO 클래스가 정책 파라미터 로드 기능을 가지고 있다고 가정)
    # state_dim, action_dim 등은 policy_params에 포함되어야 함 (PPO 클래스 생성자가 필요로 함)
    ppo_agent = PPO(
        state_dim=policy_params["state_dim"],
        action_dim=policy_params["action_dim"],
        lr_actor=policy_params["lr_actor"],
        lr_critic=policy_params["lr_critic"],
        gamma=policy_params["gamma"],
        K_epochs=policy_params["K_epochs"],
        eps_clip=policy_params["eps_clip"],
        has_continuous_action_space=policy_params["has_continuous_action_space"],
        action_std_init=policy_params["action_std"], # policy_params에 현재 action_std가 있어야 함
    )
    # Policy weight 로드용 메서드라고 가정
    ppo_agent.import_policy_params(policy_params)

    # 3. rollout 수집
    state, _ = env.reset()
    state = np.asarray(state).reshape(-1)

    total_reward = 0
    total_steps = 0
    rewards, is_terminals = [], []

    # --- 추가: 상태/행동/로그확률/state_value 저장용 리스트 ---
    states, actions, logprobs, state_values = [], [], [], []

    for t in range(cfg["max_ep_len"]):
        # select_action 내부에서 buffer에 logprobs, state_values가 채워진다고 가정
        action = ppo_agent.select_action(state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # --- 추가: 현재 transition의 데이터 기록 ---
        states.append(torch.FloatTensor(state))
        actions.append(torch.FloatTensor(action))
        
        # ppo_agent.buffer에서 마지막 요소를 가져온다고 가정
        logprobs.append(ppo_agent.buffer.logprobs[-1]) 
        state_values.append(ppo_agent.buffer.state_values[-1])
        
        rewards.append(reward)
        is_terminals.append(done)
        total_reward += reward
        total_steps += 1
        state = next_state

        if done:
            break
            
    env.close()

    # 4. 결과 반환
    return {
        "states": states,
        "actions": actions,
        "logprobs": logprobs,
        "state_values": state_values,
        "rewards": rewards,
        "is_terminals": is_terminals,
        "timesteps": total_steps,
        "episode_reward": total_reward,
    }

def merge_rollout_to_buffer(ppo_agent, rollout):
    """
    rollout 결과를 PPO 버퍼에 병합한다. 
    현재는 rollout 딕셔너리에 states/actions 등이 없을 수도 있으므로, KeyError 방지를 위해 존재하는 키만 처리한다.
    """
    buf = ppo_agent.buffer
    if "states" in rollout:
        buf.states.extend(rollout["states"])
    if "actions" in rollout:
        buf.actions.extend(rollout["actions"])
    if "logprobs" in rollout:
        buf.logprobs.extend(rollout["logprobs"])
    if "state_values" in rollout:
        buf.state_values.extend(rollout["state_values"])
    if "rewards" in rollout:
        buf.rewards.extend(rollout["rewards"])
    if "is_terminals" in rollout:
        buf.is_terminals.extend(rollout["is_terminals"])

def update_policy(ppo_agent, time_step, cfg):
    if time_step % cfg["update_timestep"] == 0:
        ppo_agent.update()

def log_training_progress(log_f, i_episode, time_step, log_running_reward, log_running_episodes, cfg):
    if time_step % cfg["log_freq"] == 0:
        if log_running_episodes > 0:
            log_avg_reward = log_running_reward / log_running_episodes
        else:
            log_avg_reward = 0.0

        log_avg_reward = round(log_avg_reward, 4)
        log_f.write(f"{i_episode},{time_step},{log_avg_reward}\n")
        log_f.flush()
        return 0.0, 0  # log_running_reward, log_running_episodes reset
    return log_running_reward, log_running_episodes

def print_training_status(i_episode, time_step, print_running_reward, print_running_episodes, cfg):
    """주기적으로 콘솔에 평균 보상을 출력하고, 통계 변수를 리셋한다."""
    if time_step % cfg["print_freq"] == 0:
        if print_running_episodes > 0:
            print_avg_reward = print_running_reward / print_running_episodes
        else:
            print_avg_reward = 0.0

        print_avg_reward = round(print_avg_reward, 2)
        print(
            f"Episode : {i_episode}\t Timestep : {time_step}\t Average Reward : {print_avg_reward}"
        )
        return 0.0, 0
    return print_running_reward, print_running_episodes

def save_model_checkpoint(ppo_agent, cfg, time_step, start_time):
    """모델을 주기적으로 저장하고, 가능하면 시각화 영상을 생성한다."""
    if time_step % cfg["save_model_freq"] == 0:
        print("--------------------------------------------------------------------------------------------")
        print("saving model at :", cfg["checkpoint_path"])
        ppo_agent.save(cfg["checkpoint_path"])
        print("model saved")
        print("Elapsed Time :", datetime.now().replace(microsecond=0) - start_time)
        print("--------------------------------------------------------------------------------------------")

@ray.remote
def collect_rollout_worker(cfg, policy_params, episodes=1, seed_offset=0):
    """ 
    Ray 워커에서 실행되는 rollout 수집 함수. 
    collect_rollout()을 여러 번 호출하고, PPO buffer에 병합 가능한 형식으로 반환한다. 
    """
    total_timesteps = 0
    total_reward_sum = 0
    all_states, all_actions, all_logprobs, all_state_values, all_rewards, all_is_terminals = [], [], [], [], [], []

    for ep in range(episodes):
        seed = seed_offset + ep
        rollout = collect_rollout(cfg["env_name"], policy_params, cfg, seed)
        
        total_timesteps += rollout["timesteps"]
        total_reward_sum += rollout["episode_reward"]
        
        all_states.extend(rollout["states"])
        all_actions.extend(rollout["actions"])
        all_logprobs.extend(rollout["logprobs"])
        all_state_values.extend(rollout["state_values"])
        all_rewards.extend(rollout["rewards"])
        all_is_terminals.extend(rollout["is_terminals"])

    return {
        "timesteps": total_timesteps,
        "num_episodes": episodes,
        "reward_sum": total_reward_sum,
        "buffer_payload": {
            "states": all_states,
            "actions": all_actions,
            "logprobs": all_logprobs,
            "state_values": all_state_values,
            "rewards": all_rewards,
            "is_terminals": all_is_terminals,
        },
    }

def aggregate_rollouts(ppo_agent, rollout_batches):
    """ 여러 워커의 rollout 결과를 PPO 버퍼에 병합한다. """
    for batch in rollout_batches:
        buffer_data = batch["buffer_payload"]
        merge_rollout_to_buffer(ppo_agent, buffer_data)

def train():
    env, ppo_agent, cfg = setup_training()
    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT):", start_time)
    print("============================================================================================")

    log_f = open(cfg["log_f_name"], "w+")
    log_f.write("episode,timestep,reward\n")

    print_running_reward = 0
    print_running_episodes = 0
    log_running_reward = 0
    log_running_episodes = 0

    time_step = 0
    i_episode = 0

    # 정책 파라미터 사전 형태로 추출
    policy_params = ppo_agent.export_policy_params() # <- PPO 클래스에 구현되어 있다고 가정

    while time_step <= cfg["max_training_timesteps"]:
        # rollout 수집 (새 env)
        rollout_data = collect_rollout(cfg["env_name"], policy_params, cfg)
        current_ep_reward = rollout_data["episode_reward"]
        time_step += rollout_data["timesteps"]

        # buffer 에 쌓기
        merge_rollout_to_buffer(ppo_agent, rollout_data)

        # policy 업데이트
        update_policy(ppo_agent, time_step, cfg)
        
        # std 감소
        if cfg["has_continuous_action_space"] and time_step % cfg["action_std_decay_freq"] == 0:
            ppo_agent.decay_action_std(cfg["action_std_decay_rate"], cfg["min_action_std"])

        # 로그 출력 및 저장
        log_running_reward, log_running_episodes = log_training_progress(
            log_f, i_episode, time_step, log_running_reward, log_running_episodes, cfg
        )
        print_running_reward, print_running_episodes = print_training_status(
            i_episode, time_step, print_running_reward, print_running_episodes, cfg
        )
        save_model_checkpoint(ppo_agent, cfg, time_step, start_time)

        # 통계 갱신
        print_running_reward += current_ep_reward
        print_running_episodes += 1
        log_running_reward += current_ep_reward
        log_running_episodes += 1
        i_episode += 1

    log_f.close()
    env.close()

    end_time = datetime.now().replace(microsecond=0)
    print("============================================================================================")
    print("Started training at (GMT):", start_time)
    print("Finished training at (GMT):", end_time)
    print("Total training time:", end_time - start_time)
    print("============================================================================================")

def parallelized_train(num_workers=4, rollout_episodes_per_worker=1):
    """ Ray 기반 병렬 수집 컨트롤 루프. """

    # 1) 공통 초기화 (환경/에이전트/설정)
    env, ppo_agent, cfg = setup_training()
    
    # 2) 타이머/로그 준비
    start_time = datetime.now().replace(microsecond=0)
    print("Started PARALLEL training at (GMT) : ", start_time)
    print("============================================================================================")
    
    # 병렬 학습 로그 파일 이름 변경 (구분을 위해)
    log_f = open(cfg["log_f_name"].replace(".csv", "_parallel.csv"), "w+")
    log_f.write("episode,timestep,reward\n")

    # 러닝 통계
    print_running_reward = 0.0
    print_running_episodes = 0
    log_running_reward = 0.0
    log_running_episodes = 0

    # 전역 타임스텝/에피소드 카운터
    time_step = 0
    i_episode = 0

    # 3) 메인 루프: 수집→집계→업데이트→로그/저장 반복
    while time_step <= cfg["max_training_timesteps"]:
        
        # 3-1) 현재 정책 파라미터를 워커에게 배포할 형태로 추출
        policy_params = ppo_agent.export_policy_params() 

        # 3-2) 워커들에 병렬 rollout 요청
        rollout_refs = [
            collect_rollout_worker.remote(
                cfg=cfg,
                policy_params=policy_params,
                episodes=rollout_episodes_per_worker,
                # 각 배치가 고유한 시드를 가지도록 오프셋 설정
                seed_offset=i_episode + w * rollout_episodes_per_worker,
            ) 
            for w in range(num_workers)
        ]

        # 3-3) 결과 수집
        rollout_batches = ray.get(rollout_refs)

        # 3-4) 버퍼 병합
        aggregate_rollouts(ppo_agent, rollout_batches)

        # 3-5) 카운터/통계 갱신
        batch_timesteps = sum(b["timesteps"] for b in rollout_batches)
        batch_episodes = sum(b["num_episodes"] for b in rollout_batches)
        batch_reward_sum = sum(b["reward_sum"] for b in rollout_batches)
        
        time_step += batch_timesteps
        i_episode += batch_episodes

        # 러닝 평균 통계 누적
        print_running_reward += batch_reward_sum
        print_running_episodes += batch_episodes
        log_running_reward += batch_reward_sum
        log_running_episodes += batch_episodes

        # 3-6) 정책 업데이트 (update_timestep 주기)
        update_policy(ppo_agent, time_step, cfg)

        # 3-7) 액션 표준편차 감소(연속 행동인 경우)
        if (
            cfg["has_continuous_action_space"] 
            and time_step % cfg["action_std_decay_freq"] == 0
        ):
            ppo_agent.decay_action_std(
                cfg["action_std_decay_rate"], 
                cfg["min_action_std"]
            )

        # 3-8) 로깅/프린트/체크포인트
        log_running_reward, log_running_episodes = log_training_progress(
            log_f, i_episode, time_step, log_running_reward, log_running_episodes, cfg
        )
        print_running_reward, print_running_episodes = print_training_status(
            i_episode, time_step, print_running_reward, print_running_episodes, cfg
        )
        save_model_checkpoint(ppo_agent, cfg, time_step, start_time)

    # 종료
    log_f.close()
    env.close()

    end_time = datetime.now().replace(microsecond=0)
    print("============================================================================================")
    print("Started PARALLEL training at (GMT) :", start_time)
    print("Finished PARALLEL training at (GMT) :", end_time)
    print("Total training time :", end_time - start_time)
    print("============================================================================================")

# ==========================================
# main entry
# ==========================================
if __name__ == "__main__":
    print("Initializing Ray...")
    # Ray를 초기화합니다. 기존 세션이 있다면 무시합니다.
    try:
        ray.init(ignore_reinit_error=True)
        print("Ray initialized successfully.")
    except Exception as e:
        print(f"Failed to initialize Ray: {e}")
        exit(1)

    # ✅ 병렬 학습 실행
    # num_workers=4: 4개의 Ray 워커를 사용하여 롤아웃 수집
    # rollout_episodes_per_worker=1: 워커당 한 번의 업데이트 사이클에서 1개의 에피소드를 수집
    parallelized_train(num_workers=4, rollout_episodes_per_worker=1)

    print("Shutting down Ray...")
    ray.shutdown()
    print("Ray has been shut down.")