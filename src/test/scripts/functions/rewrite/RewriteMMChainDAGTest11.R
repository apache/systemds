#-------------------------------------------------------------
#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
# 
#   http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
#-------------------------------------------------------------

args <- commandArgs(TRUE)
options(digits=22)
library("Matrix")

n = 2
A = matrix(1.0, n, n)
B = matrix(2.0, n, n)
C = matrix(3.0, n, n)
D = matrix(4.0, n, n)
E = matrix(5.0, n, n)
F = matrix(6.0, n, n)
G = matrix(7.0, n, n)
H = matrix(8.0, n, n)

R = (A %*% B %*% C %*% D %*% E %*% F %*% G) %*% H %*% (A %*% B %*% C %*% D %*% E %*% F %*% G)

writeMM(as(R, "CsparseMatrix"), paste(args[2], "R", sep=""));
