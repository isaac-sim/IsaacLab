* Fixed ``--checkpoint pretrained`` loading another algorithm's checkpoint for a skrl ``--algorithm`` it was not
  published for, such as IPPO. That algorithm now has its own checkpoint name and reports when none is published.
