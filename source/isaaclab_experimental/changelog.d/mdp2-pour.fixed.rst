* Fixed MDP2 task compilation when a reset event restores a command used to measure the previous episode's progress.
* Applied pending scene writes before MDP2 state reset hooks read derived fields, such as the hand
  pose after a joint reset.
