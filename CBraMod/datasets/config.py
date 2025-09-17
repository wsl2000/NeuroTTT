import yaml
class SplitConfig:
    def __init__(self, 
            session_range = None, subject_range = None, trial_range = None,
            test_split_by = None, val_split_by = None,
            test_split = None, val_split = None, 
            task = None):

        self.session_range = session_range
        self.subject_range = subject_range
        self.trial_range = trial_range

        self.test_split_by = test_split_by
        self.val_split_by = val_split_by

        self.test_split = test_split
        self.val_split = val_split
        self.task = task
        self.print_config()

    def print_config(self):
        print(f"Session range: {self.session_range}")
        print(f"Subject range: {self.subject_range}")
        print(f"Trial range: {self.trial_range}")

        print(f"Test split by: {self.test_split_by}")
        print(f"Val split by: {self.val_split_by}")

        print(f"Test split: {self.test_split}")
        print(f"Val split: {self.val_split}")

        print(f"Task: {self.task}")

    def is_test(self, sess_id, subj_id, trial_id):
        if self.test_split_by == 'session':
            if sess_id in range(self.test_split[0], self.test_split[1] + 1):
                return True
        elif self.test_split_by == 'subject':
            if subj_id in range(self.test_split[0], self.test_split[1] + 1):
                return True
        elif self.test_split_by == 'trial':
            if trial_id in range(self.test_split[0], self.test_split[1] + 1):
                return True
        return False

    def is_val(self, sess_id, subj_id, trial_id):
        if self.val_split_by == 'session':
            if sess_id in range(self.val_split[0], self.val_split[1] + 1):
                return True
        elif self.val_split_by == 'subject':
            if subj_id in range(self.val_split[0], self.val_split[1] + 1):
                return True
        elif self.val_split_by == 'trial':
            if trial_id in range(self.val_split[0], self.val_split[1] + 1):
                return True
        return False


if __name__ == "__main__":
    # read config from yaml
    config = yaml.safe_load(open("configs/speech_dataset_test_subj_val_trial.yaml", "r"))
    split_config = SplitConfig(**config)
    split_config.print_config()